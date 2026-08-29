"""
app.py
------
Entry point for the Quantitative Cell Segmentation Streamlit app.

This script only orchestrates: it wires together the modular
components in ``src/`` (image_io, segmentation, measurements,
visualization, export, ui) and holds the Streamlit session-state
needed to keep results around between reruns. Run with:

    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import io
import os

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import pyplot as plt

from src import batch, dashboard, export, image_io, measurements, metadata, project, qc, segmentation, ui, validation, vitaminp_backend, visualization


@st.cache_resource(show_spinner="Loading Cellpose-SAM model (first run downloads weights)...")
def get_model(use_gpu: bool, model_name: str):
    """Load and cache a Cellpose model across reruns.

    Cached per (use_gpu, model_name) combination so switching either the
    device or the selected model triggers a fresh (but still cached)
    load, instead of silently reusing an incompatible cached model.
    """
    return segmentation.load_model(use_gpu=use_gpu, model_name=model_name)


@st.cache_resource(show_spinner="Loading VitaminP model (first run downloads weights)...")
def get_vitaminp_model(model_type: str, device: str):
    """Load and cache a VitaminP model across reruns.

    Cached per (model_type, device) combination, mirroring
    ``get_model``'s Cellpose caching above.
    """
    return vitaminp_backend.load_vitaminp_model(model_type, device=device)


def main() -> None:
    ui.render_page_header()

    available, message = segmentation.is_cellpose_available()
    if not available:
        ui.render_warning(
            "Cellpose-SAM is not available in this environment, so "
            "segmentation is disabled (upload/preview still work). "
            + message
        )

    vitaminp_available, vitaminp_message = vitaminp_backend.is_vitaminp_available()

    mode = ui.render_mode_selector()
    if mode == "batch":
        _run_batch_mode(available)
    elif mode == "validation":
        _run_validation_mode()
    else:
        _run_single_image_mode(available, vitaminp_available)


def _run_validation_mode() -> None:
    """Scientific validation: generate synthetic images with fully
    known ground truth, run the application's real measurement
    pipeline on them, and report quantitative error for every metric
    the app computes.

    This is not a demonstration -- it is the project's primary defense
    against silent measurement regressions (e.g. a wrong calibration
    exponent, an accidentally normalized intensity image, or a channel
    mix-up), the kind of bug that produces plausible-looking but
    scientifically wrong numbers without ever raising an exception. See
    also ``tests/test_validation.py`` for the same checks as an
    automated, CI-runnable test suite.
    """
    st.subheader("Validation mode")
    st.caption(
        "This mode does not analyze your own images -- it generates "
        "synthetic microscopy images with exactly known object count, "
        "size, location, and fluorescence intensity, then checks "
        "whether the application correctly recovers that known ground "
        "truth. Treat the app's measurements as unproven until this "
        "passes."
    )

    controls = ui.render_validation_controls()
    if not controls["run_clicked"] and "validation_result" not in st.session_state:
        return

    if controls["run_clicked"]:
        with st.spinner("Generating synthetic data and validating..."):
            image_shape = (controls["image_size"], controls["image_size"])

            dataset = validation.generate_synthetic_dataset(
                n_cells=controls["n_cells"],
                image_shape=image_shape,
                noise_std=controls["noise_std"],
                microns_per_pixel=controls["microns_per_pixel"],
                extra_channel_names=["Marker"],
                seed=controls["seed"],
            )

            intensity_tolerance = validation.DEFAULT_TOLERANCES["intensity"]
            if controls["noise_std"] > 0:
                min_radius = 8.0  # matches generate_synthetic_dataset's default radius_range floor
                min_area = np.pi * min_radius**2
                intensity_tolerance = 6 * (controls["noise_std"] / np.sqrt(min_area))

            measurement_report = validation.validate_measurement_pipeline(
                dataset, tolerances={"intensity": intensity_tolerance}
            )
            spatial_report = validation.validate_spatial_measurements(
                n_a=max(controls["n_cells"] // 2, 2),
                n_b=max(controls["n_cells"] // 2, 2),
                image_shape=image_shape,
                microns_per_pixel=controls["microns_per_pixel"],
                seed=controls["seed"] + 1,
            )
            full_pipeline_result = validation.validate_full_pipeline(dataset)
            vitaminp_mif_result = validation.validate_vitaminp_mif_pipeline(
                dataset, membrane_channel_name="Marker"
            )

            st.session_state["validation_result"] = {
                "dataset": dataset,
                "measurement_report": measurement_report,
                "spatial_report": spatial_report,
                "full_pipeline_result": full_pipeline_result,
                "vitaminp_mif_result": vitaminp_mif_result,
            }

    result = st.session_state["validation_result"]
    dataset = result["dataset"]
    measurement_report = result["measurement_report"]
    spatial_report = result["spatial_report"]

    overall_passed = measurement_report.passed and spatial_report.passed

    st.divider()
    if overall_passed:
        st.success(
            "OVERALL: VALIDATION PASSED -- measured values match known "
            "ground truth within tolerance."
        )
    else:
        st.error(
            "OVERALL: VALIDATION FAILED -- see details below. Do not "
            "trust quantitative results until this passes."
        )

    st.divider()
    st.markdown("**Synthetic validation image (ground truth mask overlaid)**")
    display_img = image_io.to_uint8(dataset.image)
    overlay = visualization.create_combined_overlay(display_img, dataset.mask, fill_alpha=0.3)
    ui.render_image_preview(
        overlay, caption=f"{len(dataset.cells)} known synthetic cells"
    )

    st.divider()
    ui.render_validation_report(
        validation.report_to_dataframe(measurement_report),
        measurement_report.passed,
        "Measurement pipeline (cell count, area, centroid, fluorescence intensity)",
    )
    if measurement_report.warnings:
        for w in measurement_report.warnings:
            ui.render_warning(w)

    st.divider()
    ui.render_validation_report(
        validation.report_to_dataframe(spatial_report),
        spatial_report.passed,
        "Spatial measurements (nearest-neighbor distance)",
    )

    st.divider()
    ui.render_full_pipeline_result(result["full_pipeline_result"], label="Cellpose-SAM")

    st.divider()
    ui.render_full_pipeline_result(result["vitaminp_mif_result"], label="VitaminP (MIF)")


def _render_metadata_section(filenames: list) -> None:
    """Render the experimental metadata section (customizable fields,
    CSV upload, and a manual editable table), shared by both
    single-image and batch modes.

    Metadata is stored globally in ``st.session_state`` (keyed by
    filename, independent of any single segmentation run), so it
    naturally persists across reruns, mode switches, and re-analysis of
    the same image. Downstream code reads it directly from
    ``st.session_state["metadata_records"]``/``["metadata_fields"]``
    rather than having it threaded through function parameters.

    Args:
        filenames: Filenames of the currently uploaded image(s).
    """
    st.divider()
    st.subheader("Experimental metadata")
    st.caption(
        "Specify experimental metadata for each image, manually or via "
        "CSV upload. Appended to every cell-level and image-level result."
    )

    fields = ui.render_metadata_field_manager(key_prefix="meta")
    records = st.session_state.setdefault("metadata_records", {})

    csv_file = ui.render_metadata_csv_uploader()
    if csv_file is not None:
        if st.button("Apply CSV metadata", key="meta_apply_csv_btn"):
            if hasattr(csv_file, "seek"):
                csv_file.seek(0)
            new_records, warnings = metadata.parse_metadata_csv(csv_file.read(), fields)
            for w in warnings:
                ui.render_warning(w)
            matched = [f for f in new_records if f in filenames]
            for fname, values in new_records.items():
                records.setdefault(fname, {})
                records[fname].update(values)
            if matched:
                st.success(f"Applied CSV metadata for {len(matched)} matching image(s).")
            else:
                ui.render_warning(
                    "No CSV rows matched any currently uploaded image filename."
                )

    view_df = metadata.build_metadata_view(filenames, fields, records)
    editor_key = "metadata_editor_" + hashlib.md5(
        ",".join(sorted(filenames)).encode()
    ).hexdigest()[:8]
    edited_df = ui.render_metadata_editor(view_df, key=editor_key)
    metadata.update_records_from_view(records, edited_df)


def _current_metadata() -> tuple:
    """Fetch the current global metadata fields/records from session state."""
    fields = st.session_state.get("metadata_fields", list(metadata.DEFAULT_METADATA_FIELDS))
    records = st.session_state.get("metadata_records", {})
    return fields, records


def _run_single_image_mode(available: bool, vitaminp_available: bool) -> None:
    project_file, load_clicked = ui.render_project_loader()
    if load_clicked and project_file is not None:
        try:
            if hasattr(project_file, "seek"):
                project_file.seek(0)
            loaded_project = project.load_project(project_file.read())
            _restore_project(loaded_project)
            st.success("Project loaded -- resuming without re-running segmentation.")
            st.rerun()
        except ValueError as exc:
            ui.render_error(f"Could not load project: {exc}")

    uploaded_file = ui.render_uploader()

    if uploaded_file is not None:
        # A fresh upload always takes precedence over (and replaces)
        # any previously restored project's image.
        st.session_state.pop("restored_image_bytes", None)
        st.session_state.pop("restored_image_filename", None)
        try:
            loaded = image_io.load_image(uploaded_file)
        except Exception as exc:
            ui.render_error(f"Could not load image: {exc}")
            return
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        original_image_bytes = uploaded_file.read()
    elif "restored_image_bytes" in st.session_state:
        # No new upload this run, but a project was previously loaded:
        # reconstruct the same image from its preserved bytes so the
        # rest of this function (channel naming, calibration,
        # segmentation controls, results) renders normally -- exactly
        # as if the file had just been uploaded again.
        original_image_bytes = st.session_state["restored_image_bytes"]
        buf = io.BytesIO(original_image_bytes)
        buf.name = st.session_state["restored_image_filename"]
        try:
            loaded = image_io.load_image(buf)
        except Exception as exc:
            ui.render_error(f"Could not reload the restored project's image: {exc}")
            return
    else:
        st.info("Upload an image, or open a saved project, to get started.")
        return

    _render_metadata_section([loaded.filename])

    gpu_is_available = segmentation.gpu_available()

    # A stable identifier for the currently loaded image (filename +
    # shape), used to detect when a different image replaces this one
    # so calibration/channel widgets reset instead of keeping stale
    # values from a previous upload.
    image_key = f"{loaded.filename}:{loaded.data.shape}"

    backend = ui.render_segmentation_backend_selector(vitaminp_available)
    result_key = "segmentation_result"

    if backend == "vitaminp_he":
        _run_vitaminp_he_backend(
            loaded, image_key, original_image_bytes, vitaminp_available, gpu_is_available, result_key
        )
    elif backend == "vitaminp_mif":
        _run_vitaminp_mif_backend(
            loaded, image_key, original_image_bytes, vitaminp_available, gpu_is_available, result_key
        )
    else:
        _run_cellpose_backend(
            loaded, image_key, original_image_bytes, available, gpu_is_available, result_key
        )


def _run_cellpose_backend(
    loaded, image_key: str, original_image_bytes: bytes, available: bool,
    gpu_is_available: bool, result_key: str,
) -> None:
    """Cellpose-SAM segmentation: single fluorescence channel in, one label mask out."""
    channel_names = ui.render_channel_naming(image_key, loaded.n_channels)

    calibration = ui.render_calibration_controls(
        image_key=image_key,
        detected_um_per_pixel=loaded.pixel_size_um,
        detected_source=loaded.pixel_size_source,
    )

    # Controls live in the sidebar and need to know the channel count of
    # the currently loaded image; render them before the preview so the
    # channel selector reflects this image, not a stale prior selection.
    params = ui.render_segmentation_controls(
        n_channels=loaded.n_channels,
        gpu_is_available=gpu_is_available,
        channel_names=channel_names,
    )
    channel_index = params["channel_index"]

    # Which additional channels to measure fluorescence intensity from,
    # within each cell segmented on ``channel_index``.
    measure_channel_indices = ui.render_channel_measurement_selector(
        image_key, channel_names, loaded.n_channels, channel_index
    )

    channel_2d = image_io.get_channel(loaded, channel_index)
    display_uint8 = image_io.to_uint8(channel_2d)

    # Independent channel viewer: lets the user browse any individual
    # channel for inspection without affecting which channel is
    # segmented (defaults to the segmentation channel for a sensible
    # first view).
    st.subheader("Uploaded image")
    view_channel_index = ui.render_channel_viewer(
        image_key, channel_names, loaded.n_channels, default_index=channel_index
    )
    view_channel_2d = image_io.get_channel(loaded, view_channel_index)
    view_display_uint8 = image_io.to_uint8(view_channel_2d)
    ui.render_image_preview(
        view_display_uint8,
        caption=f"{loaded.filename} "
        f"({channel_names[view_channel_index] if loaded.is_multichannel else 'grayscale'}, "
        f"{view_channel_2d.shape[0]}x{view_channel_2d.shape[1]})",
    )

    if params["run_clicked"]:
        if not available:
            ui.render_error("Cannot run segmentation: Cellpose-SAM is not available.")
        else:
            with st.spinner("Running Cellpose-SAM segmentation..."):
                try:
                    model = get_model(params["use_gpu"], params["model_name"])
                    seg_result = segmentation.run_segmentation(
                        model,
                        channel_2d,
                        diameter=params["diameter"],
                        flow_threshold=params["flow_threshold"],
                        cellprob_threshold=params["cellprob_threshold"],
                    )
                    # Raw (unmodified) intensity arrays for every extra
                    # channel selected for fluorescence measurement,
                    # keyed by the user's assigned biological name.
                    extra_channel_images = {
                        channel_names[idx]: image_io.get_channel(loaded, idx)
                        for idx in measure_channel_indices
                    }
                    # A fresh id per run, used to namespace marker-
                    # threshold slider keys so a new segmentation result
                    # (with a different intensity distribution) never
                    # reuses a stale, now out-of-range slider value.
                    run_id = st.session_state.get("_run_counter", 0) + 1
                    st.session_state["_run_counter"] = run_id
                    # Overwriting this key (rather than creating a new
                    # one) is what makes the mask/overlay update in
                    # place on rerun, without needing to re-upload.
                    st.session_state[result_key] = {
                        "run_id": run_id,
                        "mask": seg_result.masks,
                        "n_cells": seg_result.n_cells,
                        "source_image": display_uint8,
                        "intensity_image": channel_2d,
                        "extra_channel_images": extra_channel_images,
                        "source_filename": loaded.filename,
                        "base_name": os.path.splitext(loaded.filename)[0],
                        "channel_names": channel_names,
                        "measure_channel_indices": measure_channel_indices,
                        "original_image_bytes": original_image_bytes,
                        "params_used": {
                            k: v
                            for k, v in params.items()
                            if k not in ("run_clicked", "reset_clicked")
                        },
                    }
                except segmentation.SegmentationUnavailableError as exc:
                    ui.render_error(str(exc))

    if result_key in st.session_state:
        _render_results_section(st.session_state[result_key], gpu_is_available, calibration)


def _run_vitaminp_he_backend(
    loaded, image_key: str, original_image_bytes: bytes, vitaminp_available: bool,
    gpu_is_available: bool, result_key: str,
) -> None:
    """VitaminP H&E segmentation: whole-cell segmentation directly from
    a routine H&E brightfield image -- the full RGB image is the input,
    not a single channel. "Channels" for downstream measurement are
    fixed to Hematoxylin/Eosin, recovered via color deconvolution,
    since H&E has no independent fluorescence markers to select from.
    """
    calibration = ui.render_calibration_controls(
        image_key=image_key,
        detected_um_per_pixel=loaded.pixel_size_um,
        detected_source=loaded.pixel_size_source,
    )

    if loaded.n_channels != 3:
        ui.render_error(
            f"VitaminP (H&E) requires a standard 3-channel RGB image; "
            f"this image has {loaded.n_channels} channel(s). Upload a "
            f"regular RGB H&E image (PNG/JPEG/TIFF), or switch to "
            f"Cellpose-SAM / VitaminP (MIF) for multi-channel fluorescence."
        )
        return

    rgb_image = np.stack([image_io.get_channel(loaded, i) for i in range(3)], axis=-1)
    display_uint8 = (
        rgb_image if rgb_image.dtype == np.uint8 else vitaminp_backend._to_uint8(rgb_image)
    )

    st.subheader("Uploaded image")
    ui.render_image_preview(
        display_uint8,
        caption=f"{loaded.filename} (H&E, {rgb_image.shape[0]}x{rgb_image.shape[1]})",
    )

    he_params = ui.render_vitaminp_he_controls()

    if he_params["run_clicked"]:
        if not vitaminp_available:
            ui.render_error("Cannot run segmentation: VitaminP is not available.")
        else:
            with st.spinner("Running VitaminP (H&E) segmentation..."):
                try:
                    device = "cuda" if he_params["use_gpu"] else "cpu"
                    model = get_vitaminp_model(he_params["model_type"], device)
                    seg_result = vitaminp_backend.run_he_segmentation(
                        model,
                        rgb_image,
                        branch=he_params["branch"],
                        device=device,
                        target_mpp=calibration.get("microns_per_pixel"),
                        detection_threshold=he_params["detection_threshold"],
                        min_area_um=he_params["min_area_um"],
                    )
                    stain_channels = vitaminp_backend.extract_he_stain_channels(rgb_image)
                    channel_names = ["Hematoxylin", "Eosin"]
                    # Hematoxylin is the base "intensity_image" (nuclei
                    # stain, the closest analogue to what was segmented
                    # on); Eosin is the one extra measured channel --
                    # this avoids a redundant duplicate Hematoxylin
                    # column alongside the base mean_intensity column.
                    extra_channel_images = {"Eosin": stain_channels["Eosin"]}

                    run_id = st.session_state.get("_run_counter", 0) + 1
                    st.session_state["_run_counter"] = run_id
                    st.session_state[result_key] = {
                        "run_id": run_id,
                        "mask": seg_result.masks,
                        "n_cells": seg_result.n_cells,
                        "source_image": display_uint8,
                        "intensity_image": stain_channels["Hematoxylin"],
                        "extra_channel_images": extra_channel_images,
                        "source_filename": loaded.filename,
                        "base_name": os.path.splitext(loaded.filename)[0],
                        "channel_names": channel_names,
                        "measure_channel_indices": [1],
                        "original_image_bytes": original_image_bytes,
                        "params_used": {
                            "backend": "vitaminp_he",
                            "model_name": he_params["model_type"],
                            "model_type": he_params["model_type"],
                            "branch": he_params["branch"],
                            "detection_threshold": he_params["detection_threshold"],
                            "min_area_um": he_params["min_area_um"],
                            "use_gpu": he_params["use_gpu"],
                        },
                    }
                except vitaminp_backend.VitaminPUnavailableError as exc:
                    ui.render_error(str(exc))

    if result_key in st.session_state:
        _render_results_section(st.session_state[result_key], gpu_is_available, calibration)


def _run_vitaminp_mif_backend(
    loaded, image_key: str, original_image_bytes: bytes, vitaminp_available: bool,
    gpu_is_available: bool, result_key: str,
) -> None:
    """VitaminP MIF segmentation: an alternative to Cellpose-SAM for
    multiplex fluorescence, using a designated nuclear channel plus one
    or more membrane/cytoplasm channels to find whole-cell boundaries.
    """
    channel_names = ui.render_channel_naming(image_key, loaded.n_channels)

    calibration = ui.render_calibration_controls(
        image_key=image_key,
        detected_um_per_pixel=loaded.pixel_size_um,
        detected_source=loaded.pixel_size_source,
    )

    if loaded.n_channels < 2:
        ui.render_error(
            "VitaminP (MIF) requires at least 2 channels (1 nuclear + "
            "1 membrane/cytoplasm). This image has only "
            f"{loaded.n_channels} channel(s)."
        )
        return

    mif_params = ui.render_vitaminp_mif_controls(channel_names, loaded.n_channels)

    # Which additional channels to measure fluorescence intensity from
    # -- independent of which channels VitaminP uses to FIND the cells.
    measure_channel_indices = ui.render_channel_measurement_selector(
        image_key, channel_names, loaded.n_channels, mif_params["nuclear_channel_index"]
    )

    nuclear_2d = image_io.get_channel(loaded, mif_params["nuclear_channel_index"])
    display_uint8 = image_io.to_uint8(nuclear_2d)

    st.subheader("Uploaded image")
    view_channel_index = ui.render_channel_viewer(
        image_key, channel_names, loaded.n_channels, default_index=mif_params["nuclear_channel_index"]
    )
    view_channel_2d = image_io.get_channel(loaded, view_channel_index)
    ui.render_image_preview(
        image_io.to_uint8(view_channel_2d),
        caption=f"{loaded.filename} ({channel_names[view_channel_index]}, "
        f"{view_channel_2d.shape[0]}x{view_channel_2d.shape[1]})",
    )

    if mif_params["run_clicked"]:
        if not vitaminp_available:
            ui.render_error("Cannot run segmentation: VitaminP is not available.")
        else:
            with st.spinner("Running VitaminP (MIF) segmentation..."):
                try:
                    device = "cuda" if mif_params["use_gpu"] else "cpu"
                    model = get_vitaminp_model("flex", device)
                    membrane_images = [
                        image_io.get_channel(loaded, idx)
                        for idx in mif_params["membrane_channel_indices"]
                    ]
                    seg_result = vitaminp_backend.run_mif_segmentation(
                        model,
                        nuclear_image=nuclear_2d,
                        membrane_images=membrane_images,
                        branch=mif_params["branch"],
                        device=device,
                        target_mpp=calibration.get("microns_per_pixel"),
                        detection_threshold=mif_params["detection_threshold"],
                        min_area_um=mif_params["min_area_um"],
                    )
                    extra_channel_images = {
                        channel_names[idx]: image_io.get_channel(loaded, idx)
                        for idx in measure_channel_indices
                    }

                    run_id = st.session_state.get("_run_counter", 0) + 1
                    st.session_state["_run_counter"] = run_id
                    st.session_state[result_key] = {
                        "run_id": run_id,
                        "mask": seg_result.masks,
                        "n_cells": seg_result.n_cells,
                        "source_image": display_uint8,
                        "intensity_image": nuclear_2d,
                        "extra_channel_images": extra_channel_images,
                        "source_filename": loaded.filename,
                        "base_name": os.path.splitext(loaded.filename)[0],
                        "channel_names": channel_names,
                        "measure_channel_indices": measure_channel_indices,
                        "original_image_bytes": original_image_bytes,
                        "params_used": {
                            "backend": "vitaminp_mif",
                            "model_name": "flex",
                            "model_type": "flex",
                            "channel_index": mif_params["nuclear_channel_index"],
                            "branch": mif_params["branch"],
                            "nuclear_channel_index": mif_params["nuclear_channel_index"],
                            "membrane_channel_indices": mif_params["membrane_channel_indices"],
                            "detection_threshold": mif_params["detection_threshold"],
                            "min_area_um": mif_params["min_area_um"],
                            "use_gpu": mif_params["use_gpu"],
                        },
                    }
                except vitaminp_backend.VitaminPUnavailableError as exc:
                    ui.render_error(str(exc))

    if result_key in st.session_state:
        _render_results_section(st.session_state[result_key], gpu_is_available, calibration)


def _restore_project(loaded_project) -> None:
    """Inject a loaded project's saved state into ``st.session_state``
    so single-image mode resumes exactly where the user left off,
    *without* re-running Cellpose-SAM segmentation.

    This works by pre-seeding every widget key the normal interactive
    flow would otherwise create fresh (channel names, calibration,
    segmentation parameters, marker thresholds, phenotype/spatial
    definitions, metadata) *before* those widgets are rendered again
    on the next script run, and by directly constructing a
    ``segmentation_result`` session-state entry -- exactly as a real
    "Run" click would -- from the project's saved masks instead of
    calling Cellpose-SAM.

    Args:
        loaded_project: A ``project.LoadedProject`` as returned by
            ``project.load_project``.

    Raises:
        ValueError: if the project contains no images.
    """
    manifest = loaded_project.manifest
    if not loaded_project.images:
        raise ValueError("Project file contains no images.")

    # Single-image mode only ever saves one image per project.
    filename = next(iter(loaded_project.images))
    original_bytes = loaded_project.images[filename]
    mask_current = loaded_project.masks[filename]
    mask_original = loaded_project.original_masks[filename]

    buf = io.BytesIO(original_bytes)
    buf.name = filename
    loaded = image_io.load_image(buf)
    image_key = f"{loaded.filename}:{loaded.data.shape}"

    # Persisted so subsequent reruns can reconstruct the same image
    # without the user needing to re-upload it through the normal
    # file_uploader widget (which only returns a value on the exact
    # rerun a file is chosen).
    st.session_state["restored_image_bytes"] = original_bytes
    st.session_state["restored_image_filename"] = filename

    channel_names = manifest.get("channel_names") or ["Channel 0"]
    for i, name in enumerate(channel_names):
        st.session_state[f"chan_name_{image_key}_{i}"] = name

    calibration_info = manifest.get("calibration") or {}
    mpp = calibration_info.get("microns_per_pixel")
    st.session_state["calib_image_key"] = image_key
    st.session_state["calib_enabled"] = mpp is not None
    st.session_state["calib_um_per_pixel"] = float(mpp) if mpp else 1.0
    st.session_state["calib_is_manual"] = "Manual" in (calibration_info.get("source") or "")

    seg_params = manifest.get("segmentation_params") or {}
    if seg_params.get("model_name"):
        st.session_state["seg_model_name"] = seg_params["model_name"]
    channel_index = seg_params.get("channel_index") or 0
    if loaded.n_channels > 1:
        st.session_state["seg_channel_index"] = channel_index
    if seg_params.get("use_gpu") is not None:
        st.session_state["seg_use_gpu"] = seg_params["use_gpu"]
    diameter = seg_params.get("diameter")
    st.session_state["seg_auto_diameter"] = diameter is None
    if diameter is not None:
        st.session_state["seg_diameter"] = diameter
    if seg_params.get("flow_threshold") is not None:
        st.session_state["seg_flow_threshold"] = seg_params["flow_threshold"]
    if seg_params.get("cellprob_threshold") is not None:
        st.session_state["seg_cellprob_threshold"] = seg_params["cellprob_threshold"]

    measured = manifest.get("measured_channel_indices") or []
    st.session_state[f"measure_channels_{image_key}"] = measured

    channel_2d = image_io.get_channel(loaded, channel_index)
    display_uint8 = image_io.to_uint8(channel_2d)
    extra_channel_images = {
        channel_names[idx]: image_io.get_channel(loaded, idx)
        for idx in measured
        if idx < loaded.n_channels and idx < len(channel_names)
    }

    # A fresh run id, exactly as a real "Run" click would assign --
    # guarantees mask_version starts at 0 for this id, so the
    # thresh_/phenotype_defs_/spatial_defs_ keys pre-seeded below (at
    # state_id = "{run_id}_0") are exactly what the normal render flow
    # will look up on the very next script execution.
    run_id = st.session_state.get("_run_counter", 0) + 1
    st.session_state["_run_counter"] = run_id
    state_id = f"{run_id}_0"

    st.session_state["segmentation_result"] = {
        "run_id": run_id,
        "mask": mask_original,
        "n_cells": segmentation.count_cells(mask_current),
        "source_image": display_uint8,
        "intensity_image": channel_2d,
        "extra_channel_images": extra_channel_images,
        "source_filename": loaded.filename,
        "base_name": os.path.splitext(loaded.filename)[0],
        "channel_names": channel_names,
        "measure_channel_indices": measured,
        # BUG FIX: without this, re-saving a project immediately after
        # loading it (without first re-running segmentation) silently
        # loses the "Save project" export -- build_analysis_manifest's
        # caller checks for this key and skips the export entirely when
        # it's absent, breaking the save -> load -> save round trip.
        "original_image_bytes": original_bytes,
        "params_used": seg_params,
    }

    # Seed the working (possibly manually-corrected) mask directly, so
    # quality control resumes from the saved correction, not from
    # re-copying the original -- while `mask_original` above still lets
    # "Revert to original segmentation" work correctly.
    st.session_state[f"edited_mask_{run_id}"] = mask_current
    st.session_state[f"mask_version_{run_id}"] = 0

    st.session_state[f"phenotype_defs_{state_id}"] = manifest.get("phenotype_definitions") or []
    st.session_state[f"spatial_defs_{state_id}"] = manifest.get("spatial_definitions") or []
    for marker, threshold in (manifest.get("marker_thresholds") or {}).items():
        st.session_state[f"thresh_{state_id}_{marker}"] = threshold

    meta_fields = manifest.get("metadata_fields") or list(metadata.DEFAULT_METADATA_FIELDS)
    st.session_state["metadata_fields"] = meta_fields
    records = st.session_state.setdefault("metadata_records", {})
    saved_records = manifest.get("metadata_records") or {}
    if filename in saved_records:
        records[filename] = saved_records[filename]


@st.cache_data(show_spinner="Decoding uploaded images...")
def _load_batch_images(uploaded_files) -> list:
    """Decode every uploaded batch image into a ``LoadedImage``.

    Cached (keyed by the uploaded files' content) so that, for a large
    batch of large microscopy images, decoding only happens once --
    not on every script rerun triggered by an unrelated widget
    interaction (e.g. adjusting a threshold slider), which was
    previously re-decoding the entire batch from raw bytes on every
    single interaction. ``st.cache_data`` returns an independent copy
    on every call, so later per-image mutations (e.g. applying a
    manual calibration override) never leak back into the cache.
    """
    loaded = [image_io.load_image(f) for f in uploaded_files]
    # Streamlit hashes each UploadedFile's current read position as
    # part of the cache key, and image_io.load_image() reads the file
    # (leaving its position at EOF). Without resetting it back to 0
    # here, every call would advance the position further, changing
    # the hash each time and defeating the cache entirely -- every
    # call would look like a "different" set of files.
    for f in uploaded_files:
        if hasattr(f, "seek"):
            f.seek(0)
    return loaded


def _run_batch_mode(available: bool) -> None:
    """Batch-processing entry point: upload many images, configure
    segmentation/analysis settings once, and apply them to every image.
    """
    uploaded_files = ui.render_batch_uploader()
    if not uploaded_files:
        st.info("Upload multiple images to get started with batch processing.")
        return

    try:
        loaded_images = _load_batch_images(uploaded_files)
    except Exception as exc:
        ui.render_error(f"Could not load one or more images: {exc}")
        return

    _render_metadata_section([li.filename for li in loaded_images])

    n_channels_values = {li.n_channels for li in loaded_images}
    if len(n_channels_values) > 1:
        ui.render_warning(
            "Uploaded images have different channel counts "
            f"({sorted(n_channels_values)}). Settings below are based "
            "on the first image; channels beyond an individual image's "
            "own count are skipped for that image."
        )

    reference = loaded_images[0]
    gpu_is_available = segmentation.gpu_available()

    # A stable key for this exact set of uploaded files, so widget
    # defaults reset cleanly if the batch composition changes.
    batch_key = "batch_" + hashlib.md5(
        "|".join(f"{li.filename}:{li.data.shape}" for li in loaded_images).encode()
    ).hexdigest()[:12]

    channel_names = ui.render_channel_naming(batch_key, reference.n_channels)

    calibration_strategy = ui.render_batch_calibration_controls(
        reference.pixel_size_um, reference.pixel_size_source, key_prefix=batch_key
    )

    params = ui.render_segmentation_controls(
        n_channels=reference.n_channels,
        gpu_is_available=gpu_is_available,
        channel_names=channel_names,
    )
    channel_index = params["channel_index"]

    measure_channel_indices = ui.render_channel_measurement_selector(
        batch_key, channel_names, reference.n_channels, channel_index
    )

    st.write(
        f"**{len(loaded_images)} image(s) queued:** "
        + ", ".join(li.filename for li in loaded_images)
    )

    result_key = "batch_result"
    if params["run_clicked"]:
        if not available:
            ui.render_error("Cannot run segmentation: Cellpose-SAM is not available.")
        else:
            # Apply the chosen calibration strategy uniformly across
            # every image before processing.
            if calibration_strategy["mode"] == "manual":
                for li in loaded_images:
                    li.pixel_size_um = calibration_strategy["manual_value"]
                    li.pixel_size_source = "Manual (batch)"

            try:
                model = get_model(params["use_gpu"], params["model_name"])
                progress_update = ui.create_batch_progress_display()
                batch_results = batch.process_batch(
                    loaded_images,
                    channel_index=channel_index,
                    model=model,
                    diameter=params["diameter"],
                    flow_threshold=params["flow_threshold"],
                    cellprob_threshold=params["cellprob_threshold"],
                    extra_channel_indices=measure_channel_indices,
                    channel_names=channel_names,
                    progress_callback=progress_update,
                )
                run_id = st.session_state.get("_batch_run_counter", 0) + 1
                st.session_state["_batch_run_counter"] = run_id
                st.session_state[result_key] = {
                    "run_id": run_id,
                    "results": batch_results,
                    "params_used": params,
                    "calibration_strategy": calibration_strategy,
                }
            except segmentation.SegmentationUnavailableError as exc:
                ui.render_error(str(exc))

    if result_key in st.session_state:
        _render_batch_results(st.session_state[result_key])


def _render_batch_results(state: dict) -> None:
    """Render the three batch output tables: individual-cell,
    image-level summary, and combined experiment-level.
    """
    results = state["results"]
    run_id = f"batch{state['run_id']}"

    if not results:
        ui.render_error(
            "No images were successfully processed. Check the messages "
            "above for per-image errors."
        )
        return

    n_cells_total = sum(r["n_cells"] for r in results)
    st.divider()
    ui.render_batch_summary_banner(len(results), n_cells_total)

    pooled_df = pd.concat([r["df"] for r in results], ignore_index=True)
    meta_fields, meta_records = _current_metadata()
    pooled_df = metadata.append_metadata_to_df(pooled_df, "Source_Image", meta_records, meta_fields)

    st.divider()
    ui.render_summary_metrics(measurements.summary_statistics(pooled_df))

    pooled_df, marker_thresholds = _render_marker_classification(pooled_df, run_id=run_id)
    pooled_df, phenotype_summary_df = _render_phenotype_classification(pooled_df, run_id=run_id)
    pooled_df, image_level_extra, spatial_summary_df = _render_batch_spatial_analysis(pooled_df, run_id=run_id)

    phenotype_defs = st.session_state.get(f"phenotype_defs_{run_id}", [])

    st.divider()
    st.subheader("1. Individual-cell results table")
    st.caption("Every segmented cell from every image, with its source image filename.")
    ui.render_measurements_table(pooled_df, calibration_source=None)

    st.divider()
    st.subheader("2. Image-level summary table")
    st.caption("One row per image: cell count, mean measurements, marker/phenotype breakdown.")
    image_rows = []
    for r in results:
        sub = pooled_df[pooled_df["Source_Image"] == r["filename"]]
        row = measurements.build_group_summary(
            sub,
            r["filename"],
            phenotype_defs,
            image_area_pixels=r["mask"].shape[0] * r["mask"].shape[1],
            microns_per_pixel=r["pixel_size_um"],
        )
        row.update(image_level_extra.get(r["filename"], {}))
        image_rows.append(row)
    image_level_df = pd.DataFrame(image_rows)
    image_level_df = metadata.append_metadata_to_df(image_level_df, "Group", meta_records, meta_fields)
    st.dataframe(image_level_df, width="stretch")

    st.divider()
    st.subheader("3. Combined experiment-level table")
    st.caption("A single row aggregating every cell from every image in this batch.")
    combined_row = measurements.build_group_summary(pooled_df, "ALL IMAGES (combined)", phenotype_defs)
    combined_row.update(image_level_extra.get("__combined__", {}))
    combined_df = pd.DataFrame([combined_row])
    st.dataframe(combined_df, width="stretch")

    st.divider()
    filenames = [r["filename"] for r in results]
    spatial_defs = st.session_state.get(f"spatial_defs_{run_id}", [])

    calibration_strategy = state.get("calibration_strategy", {})
    if calibration_strategy.get("mode") == "manual":
        manifest_calibration = {
            "microns_per_pixel": calibration_strategy.get("manual_value"),
            "source": "Manual (applied to all images in batch)",
        }
    else:
        manifest_calibration = {
            "microns_per_pixel": None,
            "source": "Auto-detected per image (see each image's own value in the image-level table)",
        }
    manifest = export.build_analysis_manifest(
        params_used=state.get("params_used"),
        calibration=manifest_calibration,
        marker_thresholds=marker_thresholds,
        phenotype_defs=phenotype_defs,
        spatial_defs=spatial_defs,
        n_images=len(results),
        source_filenames=filenames,
    )
    metadata_df = metadata.build_metadata_view(filenames, meta_fields, meta_records)

    # Overlays are reconstructed here (not stored per-image during
    # processing) to avoid holding them in memory for the whole batch
    # until they're actually needed for export.
    overlays = [
        visualization.create_combined_overlay(r["display_image"], r["mask"]) for r in results
    ]

    exports = [
        {
            "label": "Masks (multi-page TIFF)",
            "data": export.masks_to_multipage_tiff_bytes([r["mask"] for r in results]),
            "file_name": "batch_masks.tif",
            "mime": "image/tiff",
            "help": "Raw segmentation label masks, one page per image, in upload order.",
        },
        {
            "label": "Overlays (multi-page TIFF)",
            "data": export.images_to_multipage_tiff_bytes(overlays),
            "file_name": "batch_overlays.tif",
            "mime": "image/tiff",
            "help": "Segmentation overlays, one page per image. (PNG is single-image only.)",
        },
        {
            "label": "Individual-cell measurements (CSV)",
            "data": export.measurements_to_csv_bytes(pooled_df),
            "file_name": "batch_individual_cells.csv",
            "mime": "text/csv",
        },
        {
            "label": "Image-level summary (CSV)",
            "data": export.measurements_to_csv_bytes(image_level_df),
            "file_name": "batch_image_summary.csv",
            "mime": "text/csv",
        },
        {
            "label": "Phenotype statistics (CSV)",
            "data": (
                export.measurements_to_csv_bytes(phenotype_summary_df)
                if phenotype_summary_df is not None
                else None
            ),
            "file_name": "batch_phenotype_statistics.csv",
            "mime": "text/csv",
            "help": "Available once at least one phenotype is defined above.",
        },
        {
            "label": "Spatial measurements (CSV)",
            "data": (
                export.measurements_to_csv_bytes(spatial_summary_df)
                if spatial_summary_df is not None
                else None
            ),
            "file_name": "batch_spatial_measurements.csv",
            "mime": "text/csv",
            "help": "Available once at least one spatial analysis is defined above.",
        },
        {
            "label": "Analysis manifest (JSON)",
            "data": export.manifest_to_json_bytes(manifest),
            "file_name": "batch_analysis_manifest.json",
            "mime": "application/json",
            "help": "Software/Cellpose versions, model, parameters, thresholds, calibration, and date -- for reproducibility.",
        },
        {
            "label": "Experimental metadata (CSV)",
            "data": export.measurements_to_csv_bytes(metadata_df),
            "file_name": "batch_metadata.csv",
            "mime": "text/csv",
        },
        {
            "label": "Combined experiment-level (CSV)",
            "data": export.measurements_to_csv_bytes(combined_df),
            "file_name": "batch_combined_summary.csv",
            "mime": "text/csv",
        },
    ]
    ui.render_export_section(exports, title="Comprehensive export")

    _render_results_dashboard(image_level_df)


def _render_batch_spatial_analysis(df: pd.DataFrame, run_id: str):
    """Batch analogue of ``_render_spatial_analysis``.

    Nearest-neighbor distances must be computed separately *within*
    each image -- comparing coordinates across different images would
    be spatially meaningless -- then aggregated for the image-level and
    combined summary tables.

    Returns:
        ``(df_with_distance_columns, image_level_extra,
        spatial_summary_df)``: ``image_level_extra`` maps a filename
        (or the sentinel ``"__combined__"``) to a dict of extra summary
        columns merged into the image-level/combined tables;
        ``spatial_summary_df`` is a dedicated "spatial measurements"
        table -- one row per defined analysis, with combined
        (whole-batch) mean/median distance and threshold statistics
        (``None`` if no analyses are defined) -- exported as its own CSV.
    """
    image_level_extra: dict = {}
    if df.empty or "centroid_x" not in df.columns or "Source_Image" not in df.columns:
        return df, image_level_extra, None

    st.divider()
    st.subheader("Spatial cell-cell analysis (per image)")
    st.caption(
        "Designate Phenotype A / Phenotype B once; nearest-neighbor "
        "distances are computed separately within each image "
        "(cross-image distances would be meaningless), then aggregated "
        "into the image-level and combined summary tables below."
    )

    phenotype_defs = st.session_state.get(f"phenotype_defs_{run_id}", [])
    populations = measurements.list_available_populations(df, phenotype_defs)
    population_labels = list(populations.keys())

    defs_key = f"spatial_defs_{run_id}"
    analysis_defs = st.session_state.setdefault(defs_key, [])

    new_def = ui.render_spatial_analysis_form(population_labels, key_prefix=run_id)
    if new_def is not None:
        analysis_defs.append(new_def)

    remove_index = ui.render_spatial_analysis_list(analysis_defs)
    if remove_index is not None:
        analysis_defs.pop(remove_index)
        st.rerun()

    if not analysis_defs:
        return df, image_level_extra, None

    filenames = df["Source_Image"].unique().tolist()
    spatial_summary_rows = []

    for adef in analysis_defs:
        label_a, label_b = adef["label_a"], adef["label_b"]
        if label_a not in populations or label_b not in populations:
            ui.render_warning(
                f"Skipping spatial analysis '{label_a} vs {label_b}': "
                "one of these populations is no longer available."
            )
            continue

        col_a, val_a = populations[label_a]
        col_b, val_b = populations[label_b]

        all_a_to_b = []
        all_b_to_a = []
        unit = "px"
        unit_suffix = "px"
        compact_a = measurements.compact_population_label(label_a)
        compact_b = measurements.compact_population_label(label_b)
        col_name_a = f"Dist_{compact_a}_to_{compact_b}"
        col_name_b = f"Dist_{compact_b}_to_{compact_a}"

        for fname in filenames:
            sub = df[df["Source_Image"] == fname]
            mask_a = (sub[col_a] == val_a).to_numpy()
            mask_b = (sub[col_b] == val_b).to_numpy()

            coords_a = sub.loc[mask_a, ["centroid_x", "centroid_y"]].to_numpy(dtype=float)
            coords_b = sub.loc[mask_b, ["centroid_x", "centroid_y"]].to_numpy(dtype=float)

            img_mpp = None
            if "Microns_Per_Pixel" in sub.columns and len(sub) > 0:
                raw_val = sub["Microns_Per_Pixel"].iloc[0]
                if pd.notna(raw_val):
                    img_mpp = float(raw_val)

            result = measurements.compute_spatial_analysis(
                coords_a, coords_b, thresholds=adef["thresholds"], microns_per_pixel=img_mpp
            )
            unit = result["unit"]
            unit_suffix = "um" if unit == "\u00b5m" else "px"
            all_a_to_b.append(result["a_to_b_distances"])
            all_b_to_a.append(result["b_to_a_distances"])

            # Write per-cell distances back using this image's own row
            # labels in the pooled df -- `sub.index` gives exactly
            # those labels, in the same order as `mask_a`/`mask_b`
            # (since `sub` preserves row order), so alignment is exact.
            full_col_a = f"{col_name_a}_{unit_suffix}"
            full_col_b = f"{col_name_b}_{unit_suffix}"
            if full_col_a not in df.columns:
                df[full_col_a] = np.nan
            if full_col_b not in df.columns:
                df[full_col_b] = np.nan
            df.loc[sub.index[mask_a], full_col_a] = result["a_to_b_distances"]
            df.loc[sub.index[mask_b], full_col_b] = result["b_to_a_distances"]

            image_level_extra.setdefault(fname, {})
            image_level_extra[fname][f"Mean_NN_{label_a}_to_{label_b}_{unit_suffix}"] = (
                round(result["mean_a_to_b"], 2) if result["mean_a_to_b"] is not None else None
            )
            image_level_extra[fname][f"Median_NN_{label_a}_to_{label_b}_{unit_suffix}"] = (
                round(result["median_a_to_b"], 2) if result["median_a_to_b"] is not None else None
            )

        combined_a_to_b = np.concatenate(all_a_to_b) if all_a_to_b else np.array([])
        combined_b_to_a = np.concatenate(all_b_to_a) if all_b_to_a else np.array([])
        combo_a = measurements.summarize_distances(combined_a_to_b, thresholds=adef["thresholds"])
        combo_b = measurements.summarize_distances(combined_b_to_a, thresholds=adef["thresholds"])

        image_level_extra.setdefault("__combined__", {})
        image_level_extra["__combined__"][f"Mean_NN_{label_a}_to_{label_b}_{unit_suffix}"] = (
            round(combo_a["mean"], 2) if combo_a["mean"] is not None else None
        )
        image_level_extra["__combined__"][f"Median_NN_{label_a}_to_{label_b}_{unit_suffix}"] = (
            round(combo_a["median"], 2) if combo_a["median"] is not None else None
        )

        with st.expander(
            f"{label_a} \u2192 {label_b} spatial analysis (all images combined)", expanded=False
        ):
            ui.render_spatial_summary_metrics(
                label_a, label_b, unit, combo_a["mean"], combo_a["median"]
            )
            ui.render_distance_histogram(
                f"{label_a} \u2192 nearest {label_b} distance distribution (all images)",
                combined_a_to_b,
                adef["thresholds"],
                unit,
            )
            ui.render_spatial_threshold_table(
                label_a,
                label_b,
                unit,
                adef["thresholds"],
                combo_a["threshold_counts"],
                combo_b["threshold_counts"],
            )

        summary_row = {
            "Phenotype A": label_a,
            "Phenotype B": label_b,
            "Unit": unit,
            "N_A_total": combo_a["n"],
            "N_B_total": combo_b["n"],
            "Mean_NN_A_to_B": combo_a["mean"],
            "Median_NN_A_to_B": combo_a["median"],
            "Mean_NN_B_to_A": combo_b["mean"],
            "Median_NN_B_to_A": combo_b["median"],
        }
        for t in adef["thresholds"]:
            a_stats = combo_a["threshold_counts"].get(t, {"count": 0, "percent": 0.0})
            b_stats = combo_b["threshold_counts"].get(t, {"count": 0, "percent": 0.0})
            summary_row[f"N_A_within_{t:g}{unit_suffix}"] = a_stats["count"]
            summary_row[f"Percent_A_within_{t:g}{unit_suffix}"] = round(a_stats["percent"], 1)
            summary_row[f"N_B_within_{t:g}{unit_suffix}"] = b_stats["count"]
            summary_row[f"Percent_B_within_{t:g}{unit_suffix}"] = round(b_stats["percent"], 1)
        spatial_summary_rows.append(summary_row)

    spatial_summary_df = pd.DataFrame(spatial_summary_rows) if spatial_summary_rows else None
    return df, image_level_extra, spatial_summary_df


def _render_results_section(state: dict, gpu_is_available: bool, calibration: dict) -> None:
    """Render segmentation outputs, measurements, and export buttons."""
    original_mask = state["mask"]
    source_image = state["source_image"]
    intensity_image = state["intensity_image"]
    run_id = state.get("run_id", 0)

    # Quality control happens first: it may change which cells exist,
    # so everything downstream (display, measurements, classification,
    # phenotypes, spatial analysis, export) must use its output rather
    # than the raw Cellpose-SAM mask.
    mask, mask_version = _render_quality_control(original_mask, run_id)
    # Combined token used to namespace all downstream widget keys
    # (thresholds, phenotypes, spatial analyses): incrementing
    # mask_version on every edit guarantees those widgets never hold a
    # stale value that's out of range for the newly-edited cell
    # population (the same problem run_id alone already solved for a
    # brand-new segmentation).
    state_id = f"{run_id}_{mask_version}"

    st.divider()
    display_opts = ui.render_display_options()

    colored_mask = visualization.colorize_mask(mask)
    overlay = visualization.create_combined_overlay(
        source_image, mask, fill_alpha=display_opts["opacity"]
    )
    if display_opts["show_ids"]:
        overlay = visualization.add_cell_id_labels(overlay, mask)

    ui.render_results(
        source_image,
        mask,
        colored_mask,
        overlay,
        segmentation.count_cells(mask),
        params_used=state.get("params_used"),
        gpu_is_available=gpu_is_available,
    )

    # Calibration is applied here (not at segmentation time) so toggling
    # it or editing the µm/pixel value updates the measurements
    # immediately, without needing to rerun Cellpose-SAM. Extra-channel
    # fluorescence stats, however, use the raw arrays captured at
    # segmentation time, so they always correspond to the mask above.
    df = measurements.compute_measurements(
        mask,
        intensity_image=intensity_image,
        microns_per_pixel=calibration.get("microns_per_pixel"),
        extra_channel_images=state.get("extra_channel_images"),
    )
    df.insert(0, "Source_Image", state.get("source_filename", state.get("base_name", "image")))
    meta_fields, meta_records = _current_metadata()
    df = metadata.append_metadata_to_df(df, "Source_Image", meta_records, meta_fields)

    summary = measurements.summary_statistics(df)

    st.divider()
    ui.render_summary_metrics(summary)

    df, marker_thresholds = _render_marker_classification(df, run_id=state_id)
    df, phenotype_summary_df = _render_phenotype_classification(df, run_id=state_id)
    df, spatial_extra, spatial_summary_df = _render_spatial_analysis(df, run_id=state_id, calibration=calibration)

    ui.render_measurements_table(df, calibration_source=calibration.get("source"))

    # A one-row "image-level" summary dataset feeds both the
    # comprehensive export panel and the results dashboard, using the
    # same row format batch mode produces (so the exact same plotting
    # code works for n=1 or n=many replicates).
    phenotype_defs = st.session_state.get(f"phenotype_defs_{state_id}", [])
    spatial_defs = st.session_state.get(f"spatial_defs_{state_id}", [])
    source_filename = state.get("source_filename", state.get("base_name", "image"))
    image_row = measurements.build_group_summary(
        df,
        source_filename,
        phenotype_defs,
        image_area_pixels=mask.shape[0] * mask.shape[1],
        microns_per_pixel=calibration.get("microns_per_pixel"),
    )
    image_row.update(spatial_extra)
    image_level_df = pd.DataFrame([image_row])
    image_level_df = metadata.append_metadata_to_df(image_level_df, "Group", meta_records, meta_fields)

    st.divider()
    base_name = state["base_name"]
    manifest = export.build_analysis_manifest(
        params_used=state.get("params_used"),
        calibration=calibration,
        marker_thresholds=marker_thresholds,
        phenotype_defs=phenotype_defs,
        spatial_defs=spatial_defs,
        n_images=1,
        source_filenames=[source_filename],
    )
    metadata_df = metadata.build_metadata_view([source_filename], meta_fields, meta_records)

    # Build the "save project" archive -- everything needed to reopen
    # this exact analysis later without re-running Cellpose-SAM.
    project_manifest = {
        "channel_names": state.get("channel_names", []),
        "segmentation_channel_index": (state.get("params_used") or {}).get("channel_index", 0),
        "measured_channel_indices": state.get("measure_channel_indices", []),
        "calibration": calibration,
        "segmentation_params": state.get("params_used") or {},
        "marker_thresholds": marker_thresholds,
        "phenotype_definitions": phenotype_defs,
        "spatial_definitions": spatial_defs,
        "metadata_fields": meta_fields,
        "metadata_records": {source_filename: meta_records.get(source_filename, {})},
    }
    original_image_bytes = state.get("original_image_bytes")
    project_bytes = None
    if original_image_bytes is not None:
        project_bytes = project.save_project(
            manifest=project_manifest,
            images={source_filename: original_image_bytes},
            masks={source_filename: mask},
            original_masks={source_filename: original_mask},
        )

    exports = [
        {
            "label": "Mask (TIFF)",
            "data": export.mask_to_tiff_bytes(mask),
            "file_name": f"{base_name}_mask.tif",
            "mime": "image/tiff",
            "help": "Raw segmentation label mask.",
        },
        {
            "label": "Overlay (PNG)",
            "data": export.image_to_png_bytes(overlay),
            "file_name": f"{base_name}_overlay.png",
            "mime": "image/png",
        },
        {
            "label": "Overlay (TIFF)",
            "data": export.image_to_tiff_bytes(overlay),
            "file_name": f"{base_name}_overlay.tif",
            "mime": "image/tiff",
        },
        {
            "label": "Cell-level measurements (CSV)",
            "data": export.measurements_to_csv_bytes(df),
            "file_name": f"{base_name}_cell_measurements.csv",
            "mime": "text/csv",
        },
        {
            "label": "Image-level summary (CSV)",
            "data": export.measurements_to_csv_bytes(image_level_df),
            "file_name": f"{base_name}_image_summary.csv",
            "mime": "text/csv",
        },
        {
            "label": "Phenotype statistics (CSV)",
            "data": (
                export.measurements_to_csv_bytes(phenotype_summary_df)
                if phenotype_summary_df is not None
                else None
            ),
            "file_name": f"{base_name}_phenotype_statistics.csv",
            "mime": "text/csv",
            "help": "Available once at least one phenotype is defined above.",
        },
        {
            "label": "Spatial measurements (CSV)",
            "data": (
                export.measurements_to_csv_bytes(spatial_summary_df)
                if spatial_summary_df is not None
                else None
            ),
            "file_name": f"{base_name}_spatial_measurements.csv",
            "mime": "text/csv",
            "help": "Available once at least one spatial analysis is defined above.",
        },
        {
            "label": "Analysis manifest (JSON)",
            "data": export.manifest_to_json_bytes(manifest),
            "file_name": f"{base_name}_analysis_manifest.json",
            "mime": "application/json",
            "help": "Software/Cellpose versions, model, parameters, thresholds, calibration, and date -- for reproducibility.",
        },
        {
            "label": "Experimental metadata (CSV)",
            "data": export.measurements_to_csv_bytes(metadata_df),
            "file_name": f"{base_name}_metadata.csv",
            "mime": "text/csv",
        },
        {
            "label": "Save project (.cpseg)",
            "data": project_bytes,
            "file_name": f"{base_name}.cpseg",
            "mime": "application/zip",
            "help": (
                "Reopen this exact analysis later -- image, masks, "
                "manual corrections, thresholds, phenotypes, and "
                "metadata -- without re-running segmentation."
            ),
        },
    ]
    ui.render_export_section(exports, title="Comprehensive export")

    _render_results_dashboard(image_level_df)


def _render_results_dashboard(image_level_df: pd.DataFrame) -> None:
    """Render the Results Dashboard: pick a metric, optional metadata
    grouping, and plot type, with individual biological replicates
    always kept visible, and export the plot as high-resolution
    PNG/SVG/PDF. No statistical tests are performed.

    Shared by both single-image mode (a one-row dataset) and batch mode
    (one row per image), since both produce the same row format via
    ``measurements.build_group_summary``.

    Args:
        image_level_df: One row per replicate/image, with metadata
            (``Meta_*``) columns already appended.
    """
    if image_level_df.empty:
        return

    st.divider()
    st.subheader("Results dashboard")
    st.caption(
        "Plot experiment-level metrics, optionally grouped by "
        "metadata. Individual biological replicates (one point per "
        "image) always stay visible, even in box/violin plots. No "
        "statistical tests are performed automatically."
    )

    metrics = dashboard.available_metrics(image_level_df)
    if not metrics:
        st.info(
            "Not enough computed results yet to plot -- run "
            "segmentation (and any classification/phenotype/spatial "
            "steps above) first."
        )
        return

    meta_fields, _ = _current_metadata()
    group_options = [
        f"Meta_{f}" for f in meta_fields if f"Meta_{f}" in image_level_df.columns
    ]

    controls = ui.render_dashboard_controls(metrics, group_options, key_prefix="dash")

    fig = dashboard.render_plot(
        image_level_df,
        metric_col=controls["metric_col"],
        metric_label=controls["metric_label"],
        group_col=controls["group_col"],
        plot_type=controls["plot_type"],
    )
    ui.render_dashboard_plot(fig)

    png_bytes = dashboard.export_figure(fig, "png")
    svg_bytes = dashboard.export_figure(fig, "svg")
    pdf_bytes = dashboard.export_figure(fig, "pdf")
    ui.render_plot_export_buttons(png_bytes, svg_bytes, pdf_bytes, "dashboard_plot")

    plt.close(fig)


def _render_quality_control(original_mask: np.ndarray, run_id: int):
    """Render the segmentation quality-control section and apply any
    requested edit to a persisted working copy of the mask.

    The original (Cellpose-SAM) mask passed in is never modified --
    edits are applied to, and read back from, a separate
    ``st.session_state`` copy, so "Revert to original segmentation"
    can always restore it exactly.

    Args:
        original_mask: The unedited segmentation mask for this run.
        run_id: Identifier for the current segmentation result.

    Returns:
        ``(current_mask, mask_version)`` -- the mask to use for
        everything downstream, and an integer that increments every
        time an edit actually changes it (used to namespace downstream
        widget keys so they never go stale).
    """
    edited_key = f"edited_mask_{run_id}"
    version_key = f"mask_version_{run_id}"

    if edited_key not in st.session_state:
        st.session_state[edited_key] = original_mask.copy()
        st.session_state[version_key] = 0

    current_mask = st.session_state[edited_key]

    st.divider()
    st.subheader("Segmentation quality control")
    st.caption(
        "Edit the segmentation mask before measurements are "
        "calculated -- delete, merge, or split objects, add a missing "
        "one manually, or exclude objects automatically. All edits can "
        "be undone with \"Revert to original segmentation\"."
    )

    cell_ids = sorted(int(i) for i in np.unique(current_mask) if i != 0)
    actions = ui.render_qc_controls(
        cell_ids, current_mask.shape, key_prefix=f"run{run_id}_v{st.session_state[version_key]}"
    )

    new_mask = None
    if actions["revert_clicked"]:
        st.session_state[edited_key] = original_mask.copy()
        st.session_state[version_key] = 0
        st.success(f"Reverted to original segmentation ({segmentation.count_cells(original_mask)} cell(s)).")
        st.rerun()

    elif actions["delete_clicked"] and actions["delete_ids"]:
        new_mask = qc.delete_objects(current_mask, actions["delete_ids"])

    elif actions["merge_clicked"]:
        if len(actions["merge_ids"]) >= 2:
            new_mask = qc.merge_objects(current_mask, actions["merge_ids"])
        else:
            ui.render_warning("Select at least two objects to merge.")

    elif actions["split_clicked"]:
        if actions["split_id"] is not None:
            n_before = segmentation.count_cells(current_mask)
            candidate = qc.split_object(
                current_mask, actions["split_id"], min_distance=actions["split_sensitivity"]
            )
            if segmentation.count_cells(candidate) == n_before:
                ui.render_warning(
                    "Could not split this object -- no clear separation "
                    "found. Try lowering the split sensitivity."
                )
            else:
                new_mask = candidate
        else:
            ui.render_warning("Select an object ID to split.")

    elif actions["add_clicked"]:
        new_mask = qc.add_object(
            current_mask, actions["add_x"], actions["add_y"], actions["add_radius"]
        )

    elif actions["exclude_edge_clicked"]:
        new_mask = qc.exclude_edge_objects(current_mask)

    elif actions["exclude_min_clicked"]:
        new_mask = qc.exclude_by_area(current_mask, min_area=actions["min_area"])

    elif actions["exclude_max_clicked"]:
        new_mask = qc.exclude_by_area(current_mask, max_area=actions["max_area"])

    if new_mask is not None:
        if np.array_equal(new_mask, current_mask):
            st.info("No changes were made.")
        else:
            st.session_state[edited_key] = new_mask
            st.session_state[version_key] += 1
            st.success(
                f"Edit applied. Mask now has {segmentation.count_cells(new_mask)} cell(s)."
            )
            st.rerun()

    return st.session_state[edited_key], st.session_state[version_key]


def _render_marker_classification(df, run_id: int):
    """For every measured fluorescence channel, let the user set a
    positivity threshold (manual + interactive, via histogram and
    slider), display positive/negative counts, and record each cell's
    classification as a new column in the returned DataFrame.

    Args:
        df: Measurements DataFrame (must contain ``Mean_{Marker}``
            columns for any channel to be classified).
        run_id: Identifier for the current segmentation result, used to
            namespace threshold slider keys so they never go stale
            (out of range) when a new segmentation produces a different
            intensity distribution.

    Returns:
        ``(df, marker_thresholds)``: the DataFrame with one added
        ``{Marker}_Status`` column ("Positive"/"Negative") per
        classified channel, and a ``{marker_name: threshold_value}``
        dict recording every threshold used -- fed into the analysis
        manifest for reproducibility.
    """
    mean_columns = [c for c in df.columns if c.startswith("Mean_")]
    marker_thresholds: dict = {}
    if df.empty or not mean_columns:
        return df, marker_thresholds

    st.divider()
    st.subheader("Marker-positive classification")
    st.caption(
        "Set a positivity threshold for each channel below, based on "
        "each cell's mean fluorescence intensity. Classification "
        "updates instantly as you adjust the threshold."
    )

    for col in mean_columns:
        marker_name = col[len("Mean_") :]
        with st.expander(f"{marker_name} positivity threshold", expanded=False):
            values = df[col].to_numpy(dtype=float)
            threshold = ui.render_threshold_input(
                marker_name, values, key=f"thresh_{run_id}_{marker_name}"
            )
            ui.render_intensity_histogram(marker_name, values, threshold)

            status, class_summary = measurements.compute_marker_classification(
                values, threshold
            )
            df[f"{marker_name}_Status"] = status
            marker_thresholds[marker_name] = threshold
            ui.render_marker_classification_metrics(
                marker_name,
                class_summary["n_positive"],
                class_summary["n_negative"],
                class_summary["percent_positive"],
            )

    return df, marker_thresholds


def _render_phenotype_classification(df, run_id: int):
    """Let the user define generic multi-marker phenotypes (e.g. "IBA1+
    RAMP1+") from already-classified markers, compute per-phenotype
    statistics, and record each cell's phenotype membership as a new
    column in the returned DataFrame.

    Phenotype definitions are stored in ``st.session_state``, namespaced
    by ``run_id`` so they reset cleanly whenever a new segmentation is
    run (avoiding stale references to markers that may no longer be
    classified for a different image/channel selection).

    Args:
        df: Measurements DataFrame, already including ``{Marker}_Status``
            columns from :func:`_render_marker_classification`.
        run_id: Identifier for the current segmentation result.

    Returns:
        ``(df, summary_df)``: the DataFrame with one added
        ``Phenotype_{Label}`` column ("Yes"/"No") per defined
        phenotype, and the phenotype summary table (``None`` if no
        phenotypes are defined) -- exported as its own "phenotype
        statistics" CSV.
    """
    available_markers = [
        c[: -len("_Status")] for c in df.columns if c.endswith("_Status")
    ]
    if df.empty:
        return df, None

    st.divider()
    st.subheader("Multi-marker phenotype classification")
    st.caption(
        "Define biological cell populations as logical (AND) "
        "combinations of already-classified markers, e.g. "
        "\"IBA1+ RAMP1+\" or \"HuCD+ NOS1-\". The first marker chosen "
        "defines the parent population that percentages are reported "
        "against."
    )

    defs_key = f"phenotype_defs_{run_id}"
    phenotype_defs = st.session_state.setdefault(defs_key, [])

    new_def = ui.render_phenotype_builder_form(available_markers, key_prefix=f"run{run_id}")
    if new_def is not None:
        phenotype_defs.append(new_def)

    remove_index = ui.render_phenotype_list(phenotype_defs)
    if remove_index is not None:
        phenotype_defs.pop(remove_index)
        st.rerun()

    if not phenotype_defs:
        return df, None

    summary_rows = []
    for pdef in phenotype_defs:
        try:
            result = measurements.compute_phenotype(df, pdef["constraints"])
        except ValueError as exc:
            ui.render_warning(f"Skipping phenotype '{pdef['label']}': {exc}")
            continue

        column_name = measurements.phenotype_column_name(pdef["constraints"])
        df[column_name] = np.where(result["mask"], "Yes", "No")

        parent_marker, parent_positive = pdef["constraints"][0]
        row = {
            "Phenotype": pdef["label"],
            "Parent population": f"{parent_marker}{'+' if parent_positive else '-'}",
            "N cells": result["n_cells"],
            "N parent": result["n_parent"],
            "% of parent": round(result["percent_of_parent"], 1),
            "Mean area (px²)": (
                round(result["mean_area"], 1) if result["mean_area"] is not None else None
            ),
        }
        if result["mean_area_um2"] is not None:
            row["Mean area (µm²)"] = round(result["mean_area_um2"], 2)
        for marker, value in result["mean_intensity"].items():
            row[f"Mean_{marker}"] = round(value, 1) if value is not None else None
        summary_rows.append(row)

    summary_df = None
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        ui.render_phenotype_summary_table(summary_df)

    return df, summary_df


def _render_spatial_analysis(df, run_id: int, calibration: dict):
    """Let the user designate Phenotype A / Phenotype B and compute
    nearest-neighbor spatial statistics between them from cell centroid
    coordinates, recording per-cell distances as new columns.

    Population choices are drawn generically from whatever markers/
    phenotypes have already been classified for this result (via
    :func:`measurements.list_available_populations`) -- nothing is
    hard-coded to specific marker names; "IBA1+ macrophage" and
    "HuCD+ neuron" are just example labels a user might pick.

    Args:
        df: Measurements DataFrame, including ``centroid_x``/
            ``centroid_y`` and any ``{Marker}_Status``/``Phenotype_*``
            columns already computed.
        run_id: Identifier for the current segmentation result.
        calibration: Dict from ``ui.render_calibration_controls``, used
            to report distances in microns when spatial calibration is
            active (falls back to pixels otherwise).

    Returns:
        ``(df, spatial_extra, spatial_summary_df)``: the DataFrame with
        two added ``Dist_{A}_to_{B}_{unit}`` / ``Dist_{B}_to_{A}_{unit}``
        columns per defined spatial analysis (values only for cells in
        the respective source population, ``NaN`` elsewhere); a flat
        dict of ``{"Mean_NN_{A}_to_{B}_{unit}": value, "Median_NN_...":
        value}`` per analysis, fed into the results dashboard; and a
        "spatial measurements" summary table (one row per defined
        analysis, ``None`` if none are defined) -- exported as its own
        CSV.
    """
    spatial_extra: dict = {}
    if df.empty or "centroid_x" not in df.columns or "centroid_y" not in df.columns:
        return df, spatial_extra, None

    st.divider()
    st.subheader("Spatial cell-cell analysis")
    st.caption(
        "Designate two cell populations -- Phenotype A and Phenotype "
        "B -- and compute nearest-neighbor distances between them from "
        "cell centroid coordinates, e.g. Phenotype A = IBA1+ "
        "macrophage, Phenotype B = HuCD+ neuron."
    )

    phenotype_defs = st.session_state.get(f"phenotype_defs_{run_id}", [])
    populations = measurements.list_available_populations(df, phenotype_defs)
    population_labels = list(populations.keys())

    defs_key = f"spatial_defs_{run_id}"
    analysis_defs = st.session_state.setdefault(defs_key, [])

    new_def = ui.render_spatial_analysis_form(population_labels, key_prefix=f"run{run_id}")
    if new_def is not None:
        analysis_defs.append(new_def)

    remove_index = ui.render_spatial_analysis_list(analysis_defs)
    if remove_index is not None:
        analysis_defs.pop(remove_index)
        st.rerun()

    if not analysis_defs:
        return df, spatial_extra, None

    microns_per_pixel = calibration.get("microns_per_pixel")
    if not microns_per_pixel:
        ui.render_warning(
            "Spatial calibration is not active, so distances below are "
            "reported in pixels, not microns. Enable calibration in "
            "the sidebar for physical (\u00b5m) distances."
        )

    spatial_summary_rows = []

    for adef in analysis_defs:
        label_a, label_b = adef["label_a"], adef["label_b"]
        if label_a not in populations or label_b not in populations:
            ui.render_warning(
                f"Skipping spatial analysis '{label_a} vs {label_b}': "
                "one of these populations is no longer available."
            )
            continue

        col_a, val_a = populations[label_a]
        col_b, val_b = populations[label_b]
        mask_a = (df[col_a] == val_a).to_numpy()
        mask_b = (df[col_b] == val_b).to_numpy()

        coords_a = df.loc[mask_a, ["centroid_x", "centroid_y"]].to_numpy(dtype=float)
        coords_b = df.loc[mask_b, ["centroid_x", "centroid_y"]].to_numpy(dtype=float)

        result = measurements.compute_spatial_analysis(
            coords_a,
            coords_b,
            thresholds=adef["thresholds"],
            microns_per_pixel=microns_per_pixel,
        )

        with st.expander(f"{label_a} \u2192 {label_b} spatial analysis", expanded=False):
            ui.render_spatial_summary_metrics(
                label_a,
                label_b,
                result["unit"],
                result["mean_a_to_b"],
                result["median_a_to_b"],
            )
            ui.render_distance_histogram(
                f"{label_a} \u2192 nearest {label_b} distance distribution",
                result["a_to_b_distances"],
                adef["thresholds"],
                result["unit"],
            )
            ui.render_spatial_threshold_table(
                label_a,
                label_b,
                result["unit"],
                adef["thresholds"],
                result["threshold_counts_a"],
                result["threshold_counts_b"],
            )

        # Per-cell distance columns for the exported measurements table:
        # filled only for cells in the respective source population,
        # NaN elsewhere. ASCII "um"/"px" suffix used in the column name
        # (matching area_um2/perimeter_um elsewhere) even though the
        # on-screen unit label uses "µm".
        unit_suffix = "um" if result["unit"] == "\u00b5m" else "px"
        compact_a = measurements.compact_population_label(label_a)
        compact_b = measurements.compact_population_label(label_b)
        col_name_a = f"Dist_{compact_a}_to_{compact_b}_{unit_suffix}"
        col_name_b = f"Dist_{compact_b}_to_{compact_a}_{unit_suffix}"

        dist_col_a = np.full(len(df), np.nan)
        dist_col_a[mask_a] = result["a_to_b_distances"]
        df[col_name_a] = dist_col_a

        dist_col_b = np.full(len(df), np.nan)
        dist_col_b[mask_b] = result["b_to_a_distances"]
        df[col_name_b] = dist_col_b

        spatial_extra[f"Mean_NN_{label_a}_to_{label_b}_{unit_suffix}"] = (
            round(result["mean_a_to_b"], 2) if result["mean_a_to_b"] is not None else None
        )
        spatial_extra[f"Median_NN_{label_a}_to_{label_b}_{unit_suffix}"] = (
            round(result["median_a_to_b"], 2) if result["median_a_to_b"] is not None else None
        )

        summary_row = {
            "Phenotype A": label_a,
            "Phenotype B": label_b,
            "Unit": result["unit"],
            "N_A": result["n_a"],
            "N_B": result["n_b"],
            "Mean_NN_A_to_B": result["mean_a_to_b"],
            "Median_NN_A_to_B": result["median_a_to_b"],
            "Mean_NN_B_to_A": result["mean_b_to_a"],
            "Median_NN_B_to_A": result["median_b_to_a"],
        }
        for t in adef["thresholds"]:
            a_stats = result["threshold_counts_a"].get(t, {"count": 0, "percent": 0.0})
            b_stats = result["threshold_counts_b"].get(t, {"count": 0, "percent": 0.0})
            summary_row[f"N_A_within_{t:g}{unit_suffix}"] = a_stats["count"]
            summary_row[f"Percent_A_within_{t:g}{unit_suffix}"] = round(a_stats["percent"], 1)
            summary_row[f"N_B_within_{t:g}{unit_suffix}"] = b_stats["count"]
            summary_row[f"Percent_B_within_{t:g}{unit_suffix}"] = round(b_stats["percent"], 1)
        spatial_summary_rows.append(summary_row)

    spatial_summary_df = pd.DataFrame(spatial_summary_rows) if spatial_summary_rows else None
    return df, spatial_extra, spatial_summary_df


if __name__ == "__main__":
    main()
