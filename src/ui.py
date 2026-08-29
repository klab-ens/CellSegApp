"""
ui.py
-----
Streamlit presentation layer. Contains only widget rendering /
layout functions -- no image processing or segmentation logic lives
here. Every function takes plain data in and returns plain data
(user selections) or simply renders output; ``app.py`` orchestrates
calls into ``image_io``, ``segmentation``, ``measurements``,
``visualization``, and ``export`` based on what these functions return.
"""

from __future__ import annotations

from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless rendering backend; no display server needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.image_io import SUPPORTED_EXTENSIONS
from src.measurements import phenotype_label
from src.segmentation import AVAILABLE_MODELS, DEFAULT_MODEL

# Default values for every segmentation control, used both to initialize
# widgets and to restore them via the "Reset to defaults" button.
DEFAULT_PARAMS = {
    "model_name": DEFAULT_MODEL,
    "channel_index": 0,
    "use_gpu": False,
    "auto_diameter": True,
    "diameter": 30,
    "flow_threshold": 0.4,
    "cellprob_threshold": 0.0,
}

# Session-state keys backing each widget in render_segmentation_controls.
# Centralized here so the reset button can clear exactly these.
_WIDGET_KEYS = [
    "seg_model_name",
    "seg_channel_index",
    "seg_use_gpu",
    "seg_auto_diameter",
    "seg_diameter",
    "seg_flow_threshold",
    "seg_cellprob_threshold",
]


def render_page_header() -> None:
    """Render the app title and short description."""
    st.set_page_config(
        page_title="Quantitative Cell Segmentation",
        page_icon="\U0001F9EC",
        layout="wide",
    )
    st.title("\U0001F9EC Quantitative Cell Segmentation")
    st.caption(
        "Upload a microscopy image, segment cells with Cellpose-SAM, and "
        "export quantitative measurements."
    )


def render_project_loader() -> tuple:
    """Render the "reopen a saved project" section.

    Shown above the normal image uploader as a collapsed expander, so
    it's discoverable without being intrusive for users who don't need
    it. Loading is gated behind an explicit button click (rather than
    triggering the moment a file is chosen) so it's a one-time action,
    not something that re-applies and clobbers in-progress edits on
    every rerun.

    Returns:
        ``(uploaded_file, load_clicked)``: ``uploaded_file`` is the
        Streamlit ``UploadedFile`` for the project archive (or
        ``None``); ``load_clicked`` is ``True`` only on the exact
        rerun where "Load project" was just clicked.
    """
    with st.expander("Open a saved project (.cpseg)", expanded=False):
        st.caption(
            "Reopen a previously saved analysis project -- resumes "
            "exactly where you left off, without re-running "
            "Cellpose-SAM segmentation."
        )
        uploaded_file = st.file_uploader(
            "Project file",
            type=["cpseg", "zip"],
            key="project_file_uploader",
            label_visibility="collapsed",
        )
        load_clicked = False
        if uploaded_file is not None:
            load_clicked = st.button("Load project", key="load_project_btn", type="primary")
    return uploaded_file, load_clicked


def render_uploader():
    """Render the file uploader widget.

    Returns:
        The Streamlit ``UploadedFile`` object, or ``None`` if nothing has
        been uploaded yet.
    """
    return st.file_uploader(
        "Upload a microscopy image",
        type=SUPPORTED_EXTENSIONS,
        help="Supported formats: PNG, JPEG, TIFF, and multi-channel TIFF.",
    )


# Example biological marker names shown as guidance for channel naming.
EXAMPLE_CHANNEL_NAMES = ["DAPI", "HuC/D", "PGP9.5", "IBA1", "CD11B", "NOS1"]


def render_channel_naming(image_key: str, n_channels: int) -> list:
    """Let the user assign a biological name to each channel.

    Each channel gets its own text input, defaulting to "Channel {i}".
    Widget keys are namespaced by ``image_key`` so names naturally reset
    to defaults for a newly uploaded image (and are remembered again if
    the same image is re-selected later), without needing manual
    session-state cleanup.

    Args:
        image_key: Identifier for the currently loaded image.
        n_channels: Number of channels available in the loaded image.

    Returns:
        List of ``n_channels`` channel names (never blank -- falls back
        to "Channel {i}" if the user clears a field).
    """
    if n_channels <= 1:
        return ["Channel 0"]

    st.sidebar.header("Channel names")
    st.sidebar.caption(
        "Assign a biological marker name to each channel, e.g. "
        + ", ".join(EXAMPLE_CHANNEL_NAMES)
        + ". Names label the channel selectors below and the per-cell "
        "measurement columns (e.g. `Mean_IBA1`)."
    )
    names = []
    for i in range(n_channels):
        default_name = f"Channel {i}"
        name = st.sidebar.text_input(
            f"Channel {i} name",
            value=default_name,
            key=f"chan_name_{image_key}_{i}",
        )
        names.append(name.strip() or default_name)
    return names


def render_channel_viewer(image_key: str, names: list, n_channels: int, default_index: int = 0) -> int:
    """Let the user pick which channel to preview in the main area.

    Independent of which channel is used for segmentation -- lets the
    user browse any individual channel of a multi-channel image.

    Args:
        image_key: Identifier for the currently loaded image, used to
            reset the selection for a newly uploaded image.
        names: Channel names (from :func:`render_channel_naming`), used
            to label the options.
        n_channels: Number of channels available.
        default_index: Initial selection the first time this image is
            viewed (e.g. the current segmentation channel), for a
            sensible default.

    Returns:
        Index of the channel the user chose to view (0 if single-channel).
    """
    if n_channels <= 1:
        return 0

    default_index = min(max(default_index, 0), n_channels - 1)
    return st.selectbox(
        "View channel",
        options=list(range(n_channels)),
        index=default_index,
        format_func=lambda i: names[i] if i < len(names) else f"Channel {i}",
        key=f"view_channel_{image_key}",
        help="Browse any individual channel; this doesn't affect which channel is segmented.",
    )


def render_channel_measurement_selector(
    image_key: str, names: list, n_channels: int, segmentation_channel_index: int
) -> list:
    """Let the user pick which additional channels to measure fluorescence from.

    For each selected channel, mean/median/max/integrated intensity
    will be reported per segmented cell. Defaults to every channel
    *other than* the one used for segmentation.

    Args:
        image_key: Identifier for the currently loaded image, used to
            reset the selection for a newly uploaded image.
        names: Channel names (from :func:`render_channel_naming`).
        n_channels: Number of channels available.
        segmentation_channel_index: Index of the channel used for
            segmentation, excluded from the default selection.

    Returns:
        List of selected channel indices (possibly empty).
    """
    if n_channels <= 1:
        return []

    st.sidebar.header("Channels to measure")
    default_others = [i for i in range(n_channels) if i != segmentation_channel_index]
    selected = st.sidebar.multiselect(
        "Measure fluorescence intensity from",
        options=list(range(n_channels)),
        default=default_others,
        format_func=lambda i: names[i] if i < len(names) else f"Channel {i}",
        key=f"measure_channels_{image_key}",
        help=(
            "For each selected channel, mean/median/max/integrated "
            "intensity is reported per cell (e.g. Mean_IBA1)."
        ),
    )
    return selected


def render_calibration_controls(
    image_key: str,
    detected_um_per_pixel: Optional[float],
    detected_source: Optional[str],
) -> dict:
    """Render spatial calibration (microns-per-pixel) controls.

    Displays any auto-detected pixel-size metadata and lets the user
    override it manually. Automatically resets to the newly detected
    value whenever a different image is loaded (identified by
    ``image_key``, typically the filename + shape), so switching images
    doesn't silently keep a stale value or "manual override" flag left
    over from a previous image.

    Args:
        image_key: Identifier for the currently loaded image, used to
            detect when a new image has replaced the old one.
        detected_um_per_pixel: Auto-detected microns-per-pixel from TIFF
            metadata, or ``None`` if nothing could be detected.
        detected_source: Human-readable description of where the value
            was detected (e.g. "ImageJ metadata"), or ``None``.

    Returns:
        Dict with ``calibrated`` (bool), ``microns_per_pixel`` (float or
        ``None``), and ``source`` (str) describing where the active
        value came from.
    """
    st.sidebar.header("Spatial calibration")

    # Reset calibration widgets when a different image is loaded, so a
    # newly detected pixel size (or its absence) takes effect instead
    # of silently reusing the previous image's value.
    if st.session_state.get("calib_image_key") != image_key:
        for key in ("calib_enabled", "calib_um_per_pixel", "calib_is_manual"):
            st.session_state.pop(key, None)
        st.session_state["calib_image_key"] = image_key

    if detected_um_per_pixel is not None:
        st.sidebar.success(
            f"Detected pixel size: **{detected_um_per_pixel:.4f} µm/pixel**\n\n"
            f"Source: {detected_source}"
        )
    else:
        st.sidebar.info(
            "No pixel-size metadata detected in this image. "
            "Enter a value manually to enable calibrated measurements."
        )

    calibrated = st.sidebar.checkbox(
        "Enable spatial calibration",
        value=detected_um_per_pixel is not None,
        key="calib_enabled",
        help=(
            "When enabled, area/perimeter/diameter/axis-length "
            "measurements are also reported in physical units (µm)."
        ),
    )

    def _mark_manual_override() -> None:
        st.session_state["calib_is_manual"] = True

    default_value = detected_um_per_pixel if detected_um_per_pixel is not None else 1.0
    microns_per_pixel = st.sidebar.number_input(
        "Microns per pixel",
        min_value=0.0001,
        value=float(default_value),
        step=0.01,
        format="%.4f",
        key="calib_um_per_pixel",
        disabled=not calibrated,
        on_change=_mark_manual_override,
        help="Override the detected value, or enter it manually if nothing was detected.",
    )

    is_manual = st.session_state.get("calib_is_manual", False) or detected_um_per_pixel is None
    if not calibrated:
        source = "Not calibrated (pixel-based measurements only)"
    elif is_manual:
        source = "Manual"
    else:
        source = f"Auto-detected: {detected_source}"

    return {
        "calibrated": calibrated,
        "microns_per_pixel": microns_per_pixel if calibrated else None,
        "source": source,
    }


def render_segmentation_backend_selector(vitaminp_available: bool) -> str:
    """Render the top-level segmentation backend choice.

    Args:
        vitaminp_available: Whether the optional VitaminP backend is
            installed and its dependencies resolve (see
            ``vitaminp_backend.is_vitaminp_available``). VitaminP
            options are shown either way, but selecting one when
            unavailable surfaces a clear message rather than being
            hidden -- consistent with how Cellpose-SAM's own
            unavailability is handled elsewhere in this app.

    Returns:
        ``"cellpose"``, ``"vitaminp_he"``, or ``"vitaminp_mif"``.
    """
    st.sidebar.header("Segmentation backend")
    options = [
        "Cellpose-SAM (fluorescence)",
        "VitaminP -- H&E histology",
        "VitaminP -- Multiplex fluorescence (MIF)",
    ]
    choice = st.sidebar.radio(
        "Backend",
        options=options,
        key="segmentation_backend",
        help=(
            "Cellpose-SAM segments one fluorescence channel at a time. "
            "VitaminP (H&E) segments whole cells directly from routine "
            "H&E brightfield images -- no immunofluorescence needed. "
            "VitaminP (MIF) is an alternative to Cellpose-SAM for "
            "multiplex fluorescence, using a designated nuclear + "
            "membrane channel pair."
        ),
    )
    if not vitaminp_available and choice != options[0]:
        render_warning(
            "VitaminP is not available in this environment (install with "
            "`pip install vitaminp openslide-bin shapely`), so this "
            "backend is disabled -- upload/preview still work."
        )
    if choice == options[1]:
        return "vitaminp_he"
    if choice == options[2]:
        return "vitaminp_mif"
    return "cellpose"


def render_vitaminp_he_controls() -> dict:
    """Render VitaminP H&E segmentation parameter controls.

    Returns:
        Dict with ``model_type``, ``branch``, ``detection_threshold``,
        ``min_area_um``, ``use_gpu``, ``run_clicked``.
    """
    from src.vitaminp_backend import HE_BRANCHES, HE_MODEL_TYPES

    st.sidebar.header("VitaminP (H&E) settings")
    st.sidebar.caption(
        "Segments whole cells directly from a routine H&E brightfield "
        "image -- the full RGB image is used, not a single channel."
    )

    model_type = st.sidebar.selectbox(
        "Model",
        options=HE_MODEL_TYPES,
        key="vitaminp_he_model_type",
        help="'flex' is general-purpose (recommended); 'syn' is trained specifically for H&E-only input.",
    )
    branch = st.sidebar.radio(
        "Segment",
        options=HE_BRANCHES,
        format_func=lambda b: "Nuclei only" if b == "he_nuclei" else "Whole cell (recommended)",
        key="vitaminp_he_branch",
    )
    detection_threshold = st.sidebar.slider(
        "Detection threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        key="vitaminp_he_detection_threshold",
        help="Higher = fewer, more confident detections.",
    )
    min_area_um = st.sidebar.number_input(
        "Minimum cell area (\u00b5m\u00b2)",
        min_value=0.0,
        value=3.0,
        step=1.0,
        key="vitaminp_he_min_area_um",
    )
    use_gpu = st.sidebar.checkbox("Use GPU (if available)", value=False, key="vitaminp_he_use_gpu")

    run_clicked = st.sidebar.button(
        "Run VitaminP (H&E) segmentation", type="primary", width="stretch"
    )

    return {
        "model_type": model_type,
        "branch": branch,
        "detection_threshold": detection_threshold,
        "min_area_um": min_area_um,
        "use_gpu": use_gpu,
        "run_clicked": run_clicked,
    }


def render_vitaminp_mif_controls(channel_names: list, n_channels: int) -> dict:
    """Render VitaminP MIF segmentation parameter controls.

    Args:
        channel_names: Biological names for each channel (from
            :func:`render_channel_naming`), used to label the nuclear/
            membrane channel selectors.
        n_channels: Number of channels available in the currently
            loaded image.

    Returns:
        Dict with ``branch``, ``nuclear_channel_index``,
        ``membrane_channel_indices``, ``detection_threshold``,
        ``min_area_um``, ``use_gpu``, ``run_clicked``.
    """
    from src.vitaminp_backend import MIF_BRANCHES

    st.sidebar.header("VitaminP (MIF) settings")
    st.sidebar.caption(
        "An alternative to Cellpose-SAM for multiplex fluorescence: "
        "designate one nuclear channel and one or more membrane/"
        "cytoplasm channels."
    )

    def _label(i: int) -> str:
        return channel_names[i] if channel_names and i < len(channel_names) else f"Channel {i}"

    channel_options = list(range(n_channels))
    nuclear_channel_index = st.sidebar.selectbox(
        "Nuclear channel", options=channel_options, format_func=_label, key="vitaminp_mif_nuclear_channel"
    )
    membrane_options = [i for i in channel_options if i != nuclear_channel_index]
    membrane_channel_indices = st.sidebar.multiselect(
        "Membrane / cytoplasm channel(s)",
        options=membrane_options,
        default=membrane_options[:1],
        format_func=_label,
        key="vitaminp_mif_membrane_channels",
    )
    branch = st.sidebar.radio(
        "Segment",
        options=MIF_BRANCHES,
        format_func=lambda b: "Nuclei only" if b == "mif_nuclei" else "Whole cell (recommended)",
        key="vitaminp_mif_branch",
    )
    detection_threshold = st.sidebar.slider(
        "Detection threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        key="vitaminp_mif_detection_threshold",
    )
    min_area_um = st.sidebar.number_input(
        "Minimum cell area (\u00b5m\u00b2)",
        min_value=0.0,
        value=3.0,
        step=1.0,
        key="vitaminp_mif_min_area_um",
    )
    use_gpu = st.sidebar.checkbox("Use GPU (if available)", value=False, key="vitaminp_mif_use_gpu")

    run_clicked = st.sidebar.button(
        "Run VitaminP (MIF) segmentation",
        type="primary",
        width="stretch",
        disabled=not membrane_channel_indices,
    )
    if not membrane_channel_indices:
        st.sidebar.caption("Select at least one membrane/cytoplasm channel to run.")

    return {
        "branch": branch,
        "nuclear_channel_index": nuclear_channel_index,
        "membrane_channel_indices": membrane_channel_indices,
        "detection_threshold": detection_threshold,
        "min_area_um": min_area_um,
        "use_gpu": use_gpu,
        "run_clicked": run_clicked,
    }


def render_segmentation_controls(
    n_channels: int, gpu_is_available: bool, channel_names: Optional[list] = None
) -> dict:
    """Render all Cellpose-SAM parameter controls in the sidebar.

    Includes model selection, channel selection, GPU/CPU toggle, cell
    diameter, flow threshold, cell probability threshold, a "Run"
    button, and a "Reset to defaults" button. Widgets are backed by
    fixed ``st.session_state`` keys so their values persist across
    reruns and can be cleanly restored to defaults.

    Args:
        n_channels: Number of channels available in the currently loaded
            image (used to size the channel selector).
        gpu_is_available: Whether a usable GPU backend was detected, used
            to enable/disable the "Use GPU" checkbox.
        channel_names: Optional biological names for each channel (from
            :func:`render_channel_naming`), used to label the "Channel
            to segment" selector (e.g. "DAPI" instead of "Channel 0").
            Falls back to generic "Channel N" labels if not provided.

    Returns:
        Dict of the current parameter values plus ``run_clicked`` and
        ``reset_clicked`` booleans: ``model_name``, ``channel_index``,
        ``use_gpu``, ``diameter`` (None if auto-estimating),
        ``flow_threshold``, ``cellprob_threshold``.
    """
    st.sidebar.header("Segmentation settings")

    reset_clicked = st.sidebar.button("\u21bA Reset to defaults", width="stretch")
    if reset_clicked:
        for key in _WIDGET_KEYS:
            st.session_state.pop(key, None)
        st.rerun()

    model_name = st.sidebar.selectbox(
        "Cellpose model",
        options=AVAILABLE_MODELS,
        index=AVAILABLE_MODELS.index(DEFAULT_PARAMS["model_name"]),
        key="seg_model_name",
        help="'cpsam' is the Cellpose-SAM foundation model (recommended).",
    )

    def _channel_label(i: int) -> str:
        if channel_names and i < len(channel_names):
            return channel_names[i]
        return f"Channel {i}"

    channel_index = 0
    if n_channels > 1:
        # Guard against a stale channel index left over from a
        # previously uploaded image with a different channel count.
        stale = st.session_state.get("seg_channel_index")
        if stale is not None and stale >= n_channels:
            del st.session_state["seg_channel_index"]

        channel_index = st.sidebar.selectbox(
            "Channel to segment",
            options=list(range(n_channels)),
            format_func=_channel_label,
            key="seg_channel_index",
        )

    use_gpu = st.sidebar.checkbox(
        "Use GPU (if available)",
        value=DEFAULT_PARAMS["use_gpu"],
        key="seg_use_gpu",
        disabled=not gpu_is_available,
        help=(
            "Requires a CUDA/MPS-enabled GPU and a GPU build of torch."
            if gpu_is_available
            else "No GPU detected in this environment; running on CPU."
        ),
    )

    auto_diameter = st.sidebar.checkbox(
        "Auto-estimate cell diameter",
        value=DEFAULT_PARAMS["auto_diameter"],
        key="seg_auto_diameter",
    )
    diameter = None
    if not auto_diameter:
        diameter = st.sidebar.slider(
            "Expected cell diameter (pixels)",
            min_value=5,
            max_value=300,
            value=DEFAULT_PARAMS["diameter"],
            key="seg_diameter",
        )

    flow_threshold = st.sidebar.slider(
        "Flow threshold",
        min_value=0.0,
        max_value=3.0,
        value=DEFAULT_PARAMS["flow_threshold"],
        step=0.05,
        key="seg_flow_threshold",
        help="Higher values keep more (potentially lower-quality) masks.",
    )
    cellprob_threshold = st.sidebar.slider(
        "Cell probability threshold",
        min_value=-6.0,
        max_value=6.0,
        value=DEFAULT_PARAMS["cellprob_threshold"],
        step=0.25,
        key="seg_cellprob_threshold",
        help="Lower values detect more/fainter cells.",
    )

    params = {
        "model_name": model_name,
        "channel_index": channel_index,
        "use_gpu": use_gpu,
        "diameter": diameter,
        "flow_threshold": flow_threshold,
        "cellprob_threshold": cellprob_threshold,
    }

    st.sidebar.divider()
    render_current_parameters(params, gpu_is_available, container=st.sidebar)

    run_clicked = st.sidebar.button(
        "\u25B6 Run Cellpose-SAM segmentation", type="primary", width="stretch"
    )

    params["run_clicked"] = run_clicked
    params["reset_clicked"] = reset_clicked
    return params


def render_current_parameters(params: dict, gpu_is_available: bool, container=None) -> None:
    """Clearly display the currently selected segmentation parameters.

    Args:
        params: Dict as returned by ``render_segmentation_controls``
            (must contain model_name, channel_index, use_gpu, diameter,
            flow_threshold, cellprob_threshold) for Cellpose-SAM results,
            or by the VitaminP H&E/MIF controls (identified by a
            ``"backend"`` key) for VitaminP results.
        gpu_is_available: Whether a GPU backend was detected, used to
            annotate the device line (Cellpose-SAM only).
        container: A Streamlit container (e.g. ``st`` or ``st.sidebar``)
            to render into. Defaults to the main area (``st``).
    """
    target = container if container is not None else st

    backend = params.get("backend", "cellpose")
    if backend != "cellpose":
        _render_vitaminp_current_parameters(params, backend, target)
        return

    diameter_display = "Auto-estimate" if params.get("diameter") is None else f"{params['diameter']} px"
    if params.get("use_gpu"):
        device_display = "GPU"
    elif gpu_is_available:
        device_display = "CPU (GPU available but not selected)"
    else:
        device_display = "CPU (no GPU detected)"

    target.markdown("**Current parameters**")
    target.markdown(
        f"- Model: `{params.get('model_name', '-')}`\n"
        f"- Channel: `{params.get('channel_index', 0)}`\n"
        f"- Device: `{device_display}`\n"
        f"- Diameter: `{diameter_display}`\n"
        f"- Flow threshold: `{params.get('flow_threshold', '-')}`\n"
        f"- Cell probability threshold: `{params.get('cellprob_threshold', '-')}`"
    )


def _render_vitaminp_current_parameters(params: dict, backend: str, target) -> None:
    """Display parameters for a VitaminP (H&E or MIF) result -- a
    distinct, backend-appropriate set of fields from Cellpose-SAM's."""
    device_display = "GPU" if params.get("use_gpu") else "CPU"
    target.markdown("**Current parameters**")
    lines = [
        f"- Backend: `VitaminP ({'H&E' if backend == 'vitaminp_he' else 'MIF'})`",
        f"- Model: `{params.get('model_name', '-')}`",
        f"- Segment: `{params.get('branch', '-')}`",
        f"- Device: `{device_display}`",
        f"- Detection threshold: `{params.get('detection_threshold', '-')}`",
        f"- Minimum area: `{params.get('min_area_um', '-')} \u00b5m\u00b2`",
    ]
    if backend == "vitaminp_mif":
        lines.append(f"- Nuclear channel: `{params.get('nuclear_channel_index', '-')}`")
        lines.append(f"- Membrane channel(s): `{params.get('membrane_channel_indices', '-')}`")
    target.markdown("\n".join(lines))


def render_image_preview(image_uint8: np.ndarray, caption: str) -> None:
    """Display a single image with a caption."""
    st.image(image_uint8, caption=caption, width="stretch")


def render_display_options() -> dict:
    """Render display-only controls for the segmentation visualization.

    These affect only how the *already computed* segmentation result is
    drawn (cell ID labels, mask fill opacity) -- changing them redraws
    the overlay instantly and does not rerun Cellpose-SAM.

    Returns:
        Dict with ``show_ids`` (bool) and ``opacity`` (float, 0.0-1.0).
    """
    st.subheader("Display options")
    c1, c2 = st.columns([1, 2])
    with c1:
        show_ids = st.checkbox("Show cell ID labels", value=True, key="disp_show_ids")
    with c2:
        opacity = st.slider(
            "Mask overlay opacity",
            min_value=0.0,
            max_value=1.0,
            value=0.4,
            step=0.05,
            key="disp_opacity",
            help="Opacity of the colored cell fill drawn on the overlay panel.",
        )
    return {"show_ids": show_ids, "opacity": opacity}


def render_results(
    original_uint8: np.ndarray,
    mask: np.ndarray,
    colored_mask: np.ndarray,
    overlay: np.ndarray,
    n_cells: int,
    params_used: Optional[dict] = None,
    gpu_is_available: bool = False,
) -> None:
    """Display segmentation outputs side by side: original, overlay, mask.

    Args:
        original_uint8: The original (channel-selected) image.
        mask: Integer label mask from segmentation.
        colored_mask: RGB rendering of the mask (distinct color per cell).
        overlay: Original image with boundaries/fill/IDs overlaid.
        n_cells: Total number of segmented cells.
        params_used: Optional dict of the parameters that produced this
            result (as returned by ``render_segmentation_controls``), so
            the user can clearly see what settings generated the mask
            currently on screen even if they've since changed sliders.
        gpu_is_available: Whether a GPU backend was detected, forwarded
            to the parameter display for an accurate device label.
    """
    st.success(f"Segmentation complete: **{n_cells} cell(s)** detected.")

    if params_used:
        with st.expander("Parameters used for this result", expanded=False):
            render_current_parameters(params_used, gpu_is_available)

    st.caption(
        "Tip: hover over any image and click the expand icon to zoom in "
        "fullscreen."
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(original_uint8, caption="1. Original image", width="stretch")
    with col2:
        st.image(overlay, caption="2. Segmentation overlay", width="stretch")
    with col3:
        st.image(colored_mask, caption="3. Label mask", width="stretch")


def render_measurements_table(df: pd.DataFrame, calibration_source: Optional[str] = None) -> None:
    """Display the per-cell measurements table.

    Args:
        df: DataFrame as returned by ``measurements.compute_measurements``.
        calibration_source: If spatial calibration is active, a short
            description of where the µm/pixel value came from (shown as
            a caption so pixel-based and calibrated columns are clearly
            distinguished at a glance).
    """
    st.subheader("Per-cell measurements")
    is_calibrated = any(col.endswith("_um") or col.endswith("_um2") for col in df.columns)
    if is_calibrated:
        st.caption(
            f"Spatial calibration active ({calibration_source}). Columns "
            "ending in `_um`/`_um2` are calibrated physical-unit "
            "measurements; all other columns (e.g. `area_pixels`, "
            "`perimeter`) remain raw pixel-based measurements."
        )
    else:
        st.caption(
            "No spatial calibration applied -- all measurements below are "
            "in raw pixel units."
        )

    measured_channels = sorted(
        {col.split("_", 1)[1] for col in df.columns if col.startswith("Mean_")}
    )
    if measured_channels:
        st.caption(
            "Additional fluorescence channels measured per cell: "
            + ", ".join(f"`{name}`" for name in measured_channels)
            + " (Mean/Median/Max/Integrated intensity columns)."
        )

    if df.empty:
        st.info("No cells were segmented, so there are no measurements to show.")
    else:
        st.dataframe(df, width="stretch")


def render_summary_metrics(summary: dict) -> None:
    """Display headline summary statistics as Streamlit metrics.

    Shows: number of cells, mean/median cell area (pixel-based, always
    shown, plus calibrated µm² if spatial calibration is active), and
    mean/median fluorescence intensity.
    """
    mean_area_um2 = summary.get("mean_area_um2")
    median_area_um2 = summary.get("median_area_um2")
    is_calibrated = mean_area_um2 is not None

    n_metric_cols = 7 if is_calibrated else 5
    cols = st.columns(n_metric_cols)
    cols[0].metric("Number of cells", summary.get("n_cells", 0))

    mean_area = summary.get("mean_area")
    median_area = summary.get("median_area")
    mean_intensity = summary.get("mean_intensity")
    median_intensity = summary.get("median_intensity")

    cols[1].metric("Mean cell area (px²)", f"{mean_area:.1f}" if mean_area is not None else "-")
    cols[2].metric("Median cell area (px²)", f"{median_area:.1f}" if median_area is not None else "-")

    next_idx = 3
    if is_calibrated:
        cols[3].metric("Mean cell area (µm²)", f"{mean_area_um2:.2f}")
        cols[4].metric("Median cell area (µm²)", f"{median_area_um2:.2f}")
        next_idx = 5

    cols[next_idx].metric("Mean intensity", f"{mean_intensity:.1f}" if mean_intensity is not None else "-")
    cols[next_idx + 1].metric("Median intensity", f"{median_intensity:.1f}" if median_intensity is not None else "-")


def render_threshold_input(marker_name: str, values: np.ndarray, key: str) -> float:
    """Render a manual, interactive intensity-threshold slider for one marker.

    The slider doubles as both the "manual" control (the user sets an
    exact cutoff) and the "interactive" control (dragging it updates the
    histogram and classification counts on every rerun).

    Args:
        marker_name: Display name of the channel/marker (e.g. "HuCD").
        values: Per-cell intensity values for this marker (used only to
            set sensible slider bounds/default -- not stored or mutated).
        key: Unique widget key. Callers should namespace this by the
            current segmentation result (e.g. a run id) so the slider's
            min/max bounds never go stale relative to a new dataset.

    Returns:
        The currently selected threshold value.
    """
    if values.size == 0:
        return 0.0

    vmin, vmax = float(np.min(values)), float(np.max(values))
    if vmax <= vmin:
        vmax = vmin + 1.0  # avoid a degenerate zero-width slider

    default_threshold = float(np.median(values))
    default_threshold = min(max(default_threshold, vmin), vmax)
    step = max((vmax - vmin) / 200.0, 1e-6)

    return st.slider(
        f"{marker_name} intensity threshold",
        min_value=vmin,
        max_value=vmax,
        value=default_threshold,
        step=step,
        key=key,
        help=(
            f"Cells with {marker_name} mean intensity at or above this "
            "value are classified as positive."
        ),
    )


def render_intensity_histogram(marker_name: str, values: np.ndarray, threshold: float) -> None:
    """Plot a histogram of per-cell intensity values with the threshold marked.

    Args:
        marker_name: Display name of the channel/marker (e.g. "HuCD").
        values: Per-cell intensity values for this marker.
        threshold: The current positivity threshold, drawn as a vertical
            dashed line so the split between positive/negative cells is
            visible at a glance.
    """
    if values.size == 0:
        st.info("No cells to plot.")
        return

    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.hist(values, bins=20, color="#4C72B0", edgecolor="white")
    ax.axvline(threshold, color="crimson", linestyle="--", linewidth=2)
    ax.text(
        threshold,
        ax.get_ylim()[1] * 0.95,
        f" threshold = {threshold:.2f}",
        color="crimson",
        va="top",
        ha="left" if threshold < np.median(values) else "right",
    )
    ax.set_xlabel(f"{marker_name} mean intensity per cell")
    ax.set_ylabel("Number of cells")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def render_marker_classification_metrics(
    marker_name: str, n_positive: int, n_negative: int, percent_positive: float
) -> None:
    """Display positive/negative cell counts and percentage for one marker."""
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{marker_name}+ cells", n_positive)
    c2.metric(f"{marker_name}- cells", n_negative)
    c3.metric(f"% {marker_name}+", f"{percent_positive:.1f}%")


def render_phenotype_builder_form(available_markers: list, key_prefix: str) -> Optional[dict]:
    """Render a generic multi-marker phenotype-definition form.

    Lets the user pick a "parent" marker + state (defines the
    population percentages are reported against) and any number of
    additional marker constraints (all ANDed together), e.g. building
    "IBA1+ RAMP1+" from the markers "IBA1" and "RAMP1". Fully generic --
    works with whatever markers have already been classified, with no
    hard-coded marker names.

    Args:
        available_markers: Marker names that already have a
            ``{marker}_Status`` column (i.e. have been classified via
            the marker-positive classification controls). These are
            the only markers a phenotype can reference.
        key_prefix: Namespace for this form's widget keys (e.g. tied to
            the current segmentation run), so the form's options reset
            cleanly for a new segmentation result.

    Returns:
        A new phenotype dict ``{"label": str, "constraints": [(marker,
        is_positive), ...]}`` the moment "Add phenotype" is clicked,
        else ``None``.
    """
    if not available_markers:
        st.info(
            "Classify at least one marker above (in \"Marker-positive "
            "classification\") before defining phenotypes."
        )
        return None

    st.markdown("**Define a new phenotype**")
    col1, col2 = st.columns([2, 1])
    with col1:
        parent_marker = st.selectbox(
            "Parent marker (population percentages are relative to this)",
            options=available_markers,
            key=f"phen_parent_marker_{key_prefix}",
        )
    with col2:
        parent_sign = st.radio(
            "Parent state",
            options=["+", "-"],
            horizontal=True,
            key=f"phen_parent_sign_{key_prefix}",
        )

    child_options = [m for m in available_markers if m != parent_marker]
    child_markers = st.multiselect(
        "Additional marker constraints (optional)",
        options=child_options,
        key=f"phen_child_markers_{key_prefix}",
        help=(
            "Every selected marker must also match its chosen state "
            "for a cell to belong to this phenotype."
        ),
    )

    child_signs = {}
    if child_markers:
        cols = st.columns(len(child_markers))
        for col, marker in zip(cols, child_markers):
            with col:
                child_signs[marker] = st.radio(
                    marker,
                    options=["+", "-"],
                    horizontal=True,
                    key=f"phen_child_sign_{key_prefix}_{marker}",
                )

    constraints = [(parent_marker, parent_sign == "+")]
    constraints += [(m, child_signs[m] == "+") for m in child_markers]
    preview_label = phenotype_label(constraints)
    st.caption(f"Preview: **{preview_label}**")

    if st.button("Add phenotype", key=f"phen_add_btn_{key_prefix}"):
        return {"label": preview_label, "constraints": constraints}
    return None


def render_phenotype_list(phenotype_defs: list) -> Optional[int]:
    """Render currently defined phenotypes, each with a "Remove" button.

    Args:
        phenotype_defs: List of phenotype dicts as returned by
            :func:`render_phenotype_builder_form`.

    Returns:
        Index of the phenotype whose "Remove" button was just clicked,
        else ``None``.
    """
    if not phenotype_defs:
        st.caption("No phenotypes defined yet.")
        return None

    st.markdown("**Defined phenotypes**")
    remove_index = None
    for i, pdef in enumerate(phenotype_defs):
        col1, col2 = st.columns([5, 1])
        col1.markdown(f"- **{pdef['label']}**")
        if col2.button("Remove", key=f"phen_remove_{i}_{pdef['label']}"):
            remove_index = i
    return remove_index


def render_phenotype_summary_table(summary_df: pd.DataFrame) -> None:
    """Display the per-phenotype summary table (counts, %, mean area/intensity)."""
    if summary_df.empty:
        return
    st.markdown("**Phenotype summary**")
    st.dataframe(summary_df, width="stretch")


def render_spatial_analysis_form(available_populations: list, key_prefix: str) -> Optional[dict]:
    """Render a generic form for defining a phenotype-A vs. phenotype-B spatial analysis.

    Args:
        available_populations: Population labels to choose from (e.g.
            "IBA1+", "IBA1+ RAMP1+"), typically the keys of
            ``measurements.list_available_populations``.
        key_prefix: Namespace for this form's widget keys (e.g. tied to
            the current segmentation run).

    Returns:
        A new analysis dict ``{"label_a": str, "label_b": str,
        "thresholds": [float, ...]}`` the moment "Add spatial analysis"
        is clicked, else ``None``.
    """
    if len(available_populations) < 2:
        st.info(
            "Classify at least two cell populations above (markers or "
            "phenotypes) before running spatial analysis -- one for "
            "Phenotype A and one for Phenotype B."
        )
        return None

    st.markdown("**Define a spatial analysis**")
    col1, col2 = st.columns(2)
    with col1:
        label_a = st.selectbox(
            "Phenotype A (e.g. IBA1+ macrophage)",
            options=available_populations,
            index=0,
            key=f"spatial_pop_a_{key_prefix}",
        )
    with col2:
        default_b_index = 1 if len(available_populations) > 1 else 0
        label_b = st.selectbox(
            "Phenotype B (e.g. HuCD+ neuron)",
            options=available_populations,
            index=default_b_index,
            key=f"spatial_pop_b_{key_prefix}",
        )

    thresholds_text = st.text_input(
        "Distance thresholds (comma-separated)",
        value="10, 20, 50, 100",
        key=f"spatial_thresholds_{key_prefix}",
        help="Reported in µm if spatial calibration is active, otherwise in pixels.",
    )
    try:
        thresholds = sorted({float(t.strip()) for t in thresholds_text.split(",") if t.strip()})
    except ValueError:
        st.warning("Could not parse thresholds; using defaults (10, 20, 50, 100).")
        thresholds = [10.0, 20.0, 50.0, 100.0]

    if st.button("Add spatial analysis", key=f"spatial_add_btn_{key_prefix}"):
        return {"label_a": label_a, "label_b": label_b, "thresholds": thresholds}
    return None


def render_spatial_analysis_list(analysis_defs: list) -> Optional[int]:
    """Render currently defined spatial analyses, each with a "Remove" button.

    Args:
        analysis_defs: List of analysis dicts as returned by
            :func:`render_spatial_analysis_form`.

    Returns:
        Index of the analysis whose "Remove" button was just clicked,
        else ``None``.
    """
    if not analysis_defs:
        st.caption("No spatial analyses defined yet.")
        return None

    st.markdown("**Defined spatial analyses**")
    remove_index = None
    for i, adef in enumerate(analysis_defs):
        col1, col2 = st.columns([5, 1])
        col1.markdown(f"- **{adef['label_a']}** vs. **{adef['label_b']}**")
        if col2.button("Remove", key=f"spatial_remove_{i}_{adef['label_a']}_{adef['label_b']}"):
            remove_index = i
    return remove_index


def render_distance_histogram(
    title: str, distances: np.ndarray, thresholds: list, unit: str
) -> None:
    """Plot a histogram of nearest-neighbor distances with threshold lines.

    Args:
        title: Plot title (e.g. "IBA1+ macrophage \u2192 nearest HuCD+ neuron").
        distances: 1D array of nearest-neighbor distances (may contain
            NaN for cells with no valid target).
        thresholds: Distance thresholds to draw as vertical reference lines.
        unit: Unit label for the x-axis ("µm" or "px").
    """
    valid = distances[~np.isnan(distances)]
    if valid.size == 0:
        st.info("No valid distances to plot (one of the populations is empty).")
        return

    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.hist(valid, bins=20, color="#55A868", edgecolor="white")
    colors = plt.cm.autumn_r(np.linspace(0.3, 0.9, max(len(thresholds), 1)))
    for t, color in zip(sorted(thresholds), colors):
        ax.axvline(t, color=color, linestyle="--", linewidth=1.5)
        ax.text(t, ax.get_ylim()[1] * 0.95, f" {t:g}{unit}", color=color, va="top", fontsize=8)
    ax.set_xlabel(f"Nearest-neighbor distance ({unit})")
    ax.set_ylabel("Number of cells")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def render_spatial_summary_metrics(
    label_a: str,
    label_b: str,
    unit: str,
    mean_a_to_b: Optional[float],
    median_a_to_b: Optional[float],
) -> None:
    """Display mean/median nearest-neighbor distance metrics (A -> nearest B)."""
    c1, c2 = st.columns(2)
    c1.metric(
        f"Mean NN distance ({label_a}\u2192{label_b})",
        f"{mean_a_to_b:.2f} {unit}" if mean_a_to_b is not None else "-",
    )
    c2.metric(
        f"Median NN distance ({label_a}\u2192{label_b})",
        f"{median_a_to_b:.2f} {unit}" if median_a_to_b is not None else "-",
    )


def render_spatial_threshold_table(
    label_a: str,
    label_b: str,
    unit: str,
    thresholds: list,
    threshold_counts_a: dict,
    threshold_counts_b: dict,
) -> None:
    """Display a table of counts/percentages within each distance threshold.

    One row per threshold, reporting how many/what percent of A cells
    are within that distance of the nearest B cell, and vice versa.
    """
    rows = []
    for t in sorted(thresholds):
        a_stats = threshold_counts_a.get(t, {"count": 0, "percent": 0.0})
        b_stats = threshold_counts_b.get(t, {"count": 0, "percent": 0.0})
        rows.append(
            {
                f"Distance ({unit})": t,
                f"{label_a} within threshold of nearest {label_b}": a_stats["count"],
                f"% {label_a} within threshold": round(a_stats["percent"], 1),
                f"{label_b} within threshold of nearest {label_a}": b_stats["count"],
                f"% {label_b} within threshold": round(b_stats["percent"], 1),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch")


def render_metadata_field_manager(key_prefix: str) -> list:
    """Render controls for customizing the set of metadata fields.

    Fields persist in ``st.session_state["metadata_fields"]``
    (initialized to ``metadata.DEFAULT_METADATA_FIELDS`` on first use)
    and are mutated in place, so the returned list always reflects the
    current, customized set.

    Args:
        key_prefix: Namespace for this form's widget keys.

    Returns:
        The current list of metadata field names.
    """
    from src.metadata import DEFAULT_METADATA_FIELDS, RESERVED_COLUMN_NAMES, sanitize_field_name

    fields = st.session_state.setdefault("metadata_fields", list(DEFAULT_METADATA_FIELDS))

    st.markdown("**Customize metadata fields**")
    st.caption(
        "Default fields: "
        + ", ".join(DEFAULT_METADATA_FIELDS)
        + ". Add or remove fields to match your experiment."
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        new_field_raw = st.text_input(
            "Add a new field", key=f"meta_new_field_{key_prefix}", label_visibility="collapsed",
            placeholder="Add a new field (e.g. Timepoint)",
        )
    with col2:
        if st.button("Add field", key=f"meta_add_field_btn_{key_prefix}"):
            clean = sanitize_field_name(new_field_raw)
            if not clean:
                render_warning("Enter a field name before adding it.")
            elif clean in RESERVED_COLUMN_NAMES:
                render_warning(f"'{clean}' is a reserved name and can't be used as a field.")
            elif clean in fields:
                render_warning(f"Field '{clean}' already exists.")
            else:
                fields.append(clean)

    if fields:
        col3, col4 = st.columns([3, 1])
        with col3:
            field_to_remove = st.selectbox(
                "Remove a field",
                options=fields,
                key=f"meta_remove_select_{key_prefix}",
                label_visibility="collapsed",
            )
        with col4:
            if st.button("Remove field", key=f"meta_remove_btn_{key_prefix}"):
                fields.remove(field_to_remove)

    return fields


def render_metadata_csv_uploader():
    """Render the metadata CSV uploader.

    Returns:
        The uploaded CSV file (Streamlit ``UploadedFile``), or ``None``
        if nothing has been uploaded yet.
    """
    return st.file_uploader(
        "Upload metadata from CSV (optional)",
        type=["csv"],
        help=(
            "CSV needs a 'Filename' column matching the uploaded "
            "image(s), plus any of the current metadata fields as "
            "additional columns."
        ),
    )


def render_metadata_editor(view_df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Render the editable per-image metadata table.

    Args:
        view_df: Table from ``metadata.build_metadata_view`` (one row
            per currently uploaded image).
        key: Widget key -- callers should change this whenever the set
            of uploaded images changes, so the table's rows refresh
            (see the metadata section's key-hashing strategy).

    Returns:
        The (possibly user-edited) DataFrame.
    """
    st.markdown("**Edit metadata per image**")
    return st.data_editor(
        view_df,
        key=key,
        width="stretch",
        num_rows="fixed",
        disabled=["Filename"],
    )


def render_mode_selector() -> str:
    """Render the top-level Single image / Batch processing / Validation mode toggle.

    Returns:
        ``"single"``, ``"batch"``, or ``"validation"``.
    """
    choice = st.sidebar.radio(
        "Processing mode",
        options=["Single image", "Batch processing", "Validation"],
        key="processing_mode",
        help=(
            "Batch processing lets you apply the same settings to many "
            "images at once. Validation checks the measurement pipeline "
            "against synthetic images with known ground truth."
        ),
    )
    if choice == "Batch processing":
        return "batch"
    if choice == "Validation":
        return "validation"
    return "single"


def render_batch_uploader():
    """Render the multi-file uploader for batch processing.

    Returns:
        List of Streamlit ``UploadedFile`` objects (empty if none
        uploaded yet).
    """
    files = st.file_uploader(
        "Upload multiple microscopy images",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=True,
        help="Supported formats: PNG, JPEG, TIFF, and multi-channel TIFF.",
    )
    return files or []


def render_batch_calibration_controls(
    sample_detected_um_per_pixel, sample_detected_source, key_prefix: str
) -> dict:
    """Render the batch spatial-calibration strategy control.

    Unlike single-image mode (one detected value to confirm/override),
    batch mode must choose a *strategy* applied uniformly across every
    image, since each image may have its own (or no) detected pixel
    size.

    Args:
        sample_detected_um_per_pixel: Auto-detected pixel size from the
            first uploaded image, shown only as an illustrative example.
        sample_detected_source: Where that example value was detected.
        key_prefix: Namespace for this form's widget keys.

    Returns:
        Dict with ``mode`` (``"auto"`` or ``"manual"``) and
        ``manual_value`` (float, only meaningful when ``mode`` is
        ``"manual"``).
    """
    st.sidebar.header("Spatial calibration (batch)")
    if sample_detected_um_per_pixel is not None:
        st.sidebar.caption(
            f"First image's metadata suggests "
            f"**{sample_detected_um_per_pixel:.4f} µm/pixel** "
            f"({sample_detected_source}). Other images are read "
            f"individually if \"Auto-detect\" is selected."
        )
    mode_choice = st.sidebar.radio(
        "Calibration strategy",
        options=["Auto-detect per image", "Manual (same value for all images)"],
        key=f"batch_calib_mode_{key_prefix}",
    )
    manual_value = None
    if mode_choice.startswith("Manual"):
        manual_value = st.sidebar.number_input(
            "Microns per pixel (applied to every image)",
            min_value=0.0001,
            value=float(sample_detected_um_per_pixel or 1.0),
            step=0.01,
            format="%.4f",
            key=f"batch_calib_value_{key_prefix}",
        )
    return {
        "mode": "manual" if mode_choice.startswith("Manual") else "auto",
        "manual_value": manual_value,
    }


def create_batch_progress_display():
    """Create the persistent progress-bar/status placeholders for a batch run.

    Call once before the processing loop starts; use the returned
    ``update(done, total, message)`` function as the loop's progress
    callback.

    Returns:
        A callable ``update(done, total, message)`` that advances the
        progress bar and status text. Error messages (prefixed with
        ``"ERROR:"``) are shown as warnings rather than plain status.
    """
    progress_bar = st.progress(0)
    status = st.empty()

    def update(done: int, total: int, message: str) -> None:
        fraction = done / total if total > 0 else 1.0
        progress_bar.progress(min(max(fraction, 0.0), 1.0))
        if message.startswith("ERROR"):
            status.warning(f"({done}/{total}) {message}")
        else:
            status.text(f"({done}/{total}) Processed: {message}")

    return update


def render_batch_summary_banner(n_images: int, n_cells_total: int) -> None:
    """Display a short banner summarizing the completed batch run."""
    st.success(
        f"Batch complete: **{n_images} image(s)** processed, "
        f"**{n_cells_total} cell(s)** detected in total."
    )


def render_dashboard_controls(metrics: dict, group_options: list, key_prefix: str) -> dict:
    """Render Results Dashboard controls: metric, grouping, plot type.

    Args:
        metrics: Dict of {display_label: column_name} from
            ``dashboard.available_metrics``.
        group_options: Metadata column names available to group by
            (display-ready; ``"(none)"`` is always prepended).
        key_prefix: Namespace for this form's widget keys.

    Returns:
        Dict with ``metric_label``, ``metric_col``, ``group_col``
        (``None`` if "(none)" was selected), and ``plot_type``.
    """
    col1, col2, col3 = st.columns(3)
    with col1:
        metric_label = st.selectbox(
            "Metric", options=list(metrics.keys()), key=f"dash_metric_{key_prefix}"
        )
    with col2:
        options = ["(none)"] + list(group_options)
        group_label = st.selectbox("Group by", options=options, key=f"dash_group_{key_prefix}")
    with col3:
        plot_type = st.selectbox(
            "Plot type",
            options=["Scatter", "Box", "Violin", "Histogram"],
            key=f"dash_plot_type_{key_prefix}",
        )

    return {
        "metric_label": metric_label,
        "metric_col": metrics[metric_label],
        "group_col": None if group_label == "(none)" else group_label,
        "plot_type": plot_type,
    }


def render_dashboard_plot(fig) -> None:
    """Display a dashboard plot figure (kept open for subsequent export)."""
    st.pyplot(fig, clear_figure=False)


def render_plot_export_buttons(png_bytes: bytes, svg_bytes: bytes, pdf_bytes: bytes, base_filename: str) -> None:
    """Render high-resolution PNG/SVG/PDF download buttons for a dashboard plot."""
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        "Download PNG", data=png_bytes, file_name=f"{base_filename}.png", mime="image/png"
    )
    c2.download_button(
        "Download SVG", data=svg_bytes, file_name=f"{base_filename}.svg", mime="image/svg+xml"
    )
    c3.download_button(
        "Download PDF", data=pdf_bytes, file_name=f"{base_filename}.pdf", mime="application/pdf"
    )


def render_qc_controls(cell_ids: list, mask_shape: tuple, key_prefix: str) -> dict:
    """Render segmentation quality-control controls: delete, merge,
    split, manually add objects, and automatic edge/area exclusion
    filters.

    This function only renders widgets and reports which action (if
    any) was just triggered this run -- it never touches the mask
    itself; the caller applies the corresponding function from the
    ``qc`` module.

    Args:
        cell_ids: Sorted list of cell IDs currently present in the
            working mask (populates the delete/merge/split selectors).
        mask_shape: ``(height, width)`` of the mask, used to bound the
            "add object" coordinate/radius inputs.
        key_prefix: Namespace for this form's widget keys (e.g. tied to
            the current segmentation run and edit version), so options
            reset cleanly whenever the underlying mask changes.

    Returns:
        Dict describing the requested action and its parameters:
        ``delete_clicked``/``delete_ids``, ``merge_clicked``/
        ``merge_ids``, ``split_clicked``/``split_id``/
        ``split_sensitivity``, ``add_clicked``/``add_x``/``add_y``/
        ``add_radius``, ``exclude_edge_clicked``,
        ``exclude_min_clicked``/``min_area``,
        ``exclude_max_clicked``/``max_area``, ``revert_clicked``.
    """
    height, width = mask_shape

    st.markdown("**Delete / merge objects**")
    col1, col2 = st.columns(2)
    with col1:
        delete_ids = st.multiselect(
            "Object ID(s) to delete",
            options=cell_ids,
            key=f"qc_delete_ids_{key_prefix}",
        )
        delete_clicked = st.button("Delete selected", key=f"qc_delete_btn_{key_prefix}")
    with col2:
        merge_ids = st.multiselect(
            "Object IDs to merge (select 2+)",
            options=cell_ids,
            key=f"qc_merge_ids_{key_prefix}",
        )
        merge_clicked = st.button("Merge selected", key=f"qc_merge_btn_{key_prefix}")

    st.markdown("**Split / add objects**")
    col3, col4 = st.columns(2)
    with col3:
        split_id = st.selectbox(
            "Object ID to split",
            options=[None] + cell_ids,
            format_func=lambda v: "-- select --" if v is None else str(v),
            key=f"qc_split_id_{key_prefix}",
        )
        split_sensitivity = st.slider(
            "Split sensitivity (min. distance, px)",
            min_value=2,
            max_value=100,
            value=10,
            key=f"qc_split_sens_{key_prefix}",
            help="Smaller values split more aggressively (more pieces).",
        )
        split_clicked = st.button("Split object", key=f"qc_split_btn_{key_prefix}")
    with col4:
        add_x = st.number_input(
            "New object center X (px)",
            min_value=0,
            max_value=max(width - 1, 0),
            value=width // 2,
            key=f"qc_add_x_{key_prefix}",
        )
        add_y = st.number_input(
            "New object center Y (px)",
            min_value=0,
            max_value=max(height - 1, 0),
            value=height // 2,
            key=f"qc_add_y_{key_prefix}",
        )
        add_radius = st.number_input(
            "New object radius (px)",
            min_value=1,
            max_value=max(min(height, width) // 2, 1),
            value=min(10, max(min(height, width) // 2, 1)),
            key=f"qc_add_radius_{key_prefix}",
        )
        add_clicked = st.button("Add object", key=f"qc_add_btn_{key_prefix}")

    st.markdown("**Automatic exclusion filters**")
    col5, col6, col7 = st.columns(3)
    with col5:
        st.caption("Objects touching any image border")
        exclude_edge_clicked = st.button(
            "Exclude edge-touching objects", key=f"qc_edge_btn_{key_prefix}"
        )
    with col6:
        min_area = st.number_input(
            "Minimum area (px)", min_value=0, value=0, key=f"qc_min_area_{key_prefix}"
        )
        exclude_min_clicked = st.button(
            "Exclude below minimum", key=f"qc_min_btn_{key_prefix}"
        )
    with col7:
        max_area = st.number_input(
            "Maximum area (px)",
            min_value=0,
            value=int(height * width),
            key=f"qc_max_area_{key_prefix}",
        )
        exclude_max_clicked = st.button(
            "Exclude above maximum", key=f"qc_max_btn_{key_prefix}"
        )

    revert_clicked = st.button(
        "\u21bA Revert to original segmentation", key=f"qc_revert_btn_{key_prefix}"
    )

    return {
        "delete_clicked": delete_clicked,
        "delete_ids": delete_ids,
        "merge_clicked": merge_clicked,
        "merge_ids": merge_ids,
        "split_clicked": split_clicked,
        "split_id": split_id,
        "split_sensitivity": split_sensitivity,
        "add_clicked": add_clicked,
        "add_x": add_x,
        "add_y": add_y,
        "add_radius": add_radius,
        "exclude_edge_clicked": exclude_edge_clicked,
        "exclude_min_clicked": exclude_min_clicked,
        "min_area": min_area,
        "exclude_max_clicked": exclude_max_clicked,
        "max_area": max_area,
        "revert_clicked": revert_clicked,
    }


def render_export_section(exports: list, title: str = "Export") -> None:
    """Render a grid of download buttons for a comprehensive export section.

    Args:
        exports: List of dicts, each describing one downloadable file:
            ``label`` (button text), ``data`` (bytes), ``file_name``,
            ``mime``, and optionally ``help`` (tooltip text). Entries
            whose ``data`` is ``None`` are skipped -- e.g. "Phenotype
            statistics" has no data (and is omitted) until at least one
            phenotype has been defined.
        title: Section heading.
    """
    available = [e for e in exports if e.get("data") is not None]
    if not available:
        st.info("Nothing to export yet.")
        return

    st.subheader(title)
    cols_per_row = 3
    for i in range(0, len(available), cols_per_row):
        row_items = available[i : i + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, item in zip(cols, row_items):
            col.download_button(
                item["label"],
                data=item["data"],
                file_name=item["file_name"],
                mime=item["mime"],
                help=item.get("help"),
                key=f"export_{item['file_name']}",
            )


def render_error(message: str) -> None:
    """Render a user-facing error banner."""
    st.error(message)


def render_warning(message: str) -> None:
    """Render a user-facing warning banner."""
    st.warning(message)


def render_validation_controls() -> dict:
    """Render controls for configuring a synthetic validation run.

    Returns:
        Dict with ``n_cells``, ``image_size``, ``noise_std``,
        ``microns_per_pixel`` (``None`` if calibration is disabled),
        ``seed``, and ``run_clicked``.
    """
    st.subheader("Validation settings")
    st.caption(
        "Generates a synthetic image with fully known object count, "
        "size, location, and fluorescence intensity, then checks the "
        "application's actual measurement pipeline against that known "
        "ground truth."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        n_cells = st.number_input(
            "Number of synthetic cells", min_value=1, max_value=200, value=20, step=1
        )
    with col2:
        image_size = st.number_input(
            "Image size (px, square)", min_value=128, max_value=2048, value=512, step=64
        )
    with col3:
        seed = st.number_input("Random seed", min_value=0, max_value=99999, value=0, step=1)

    col4, col5 = st.columns(2)
    with col4:
        noise_std = st.slider(
            "Pixel noise (std. dev.)",
            min_value=0,
            max_value=500,
            value=0,
            step=10,
            help=(
                "0 = perfectly uniform fill within each cell, letting "
                "validation check for an essentially exact match. A "
                "positive value adds realistic Gaussian pixel noise, "
                "validated with a statistically-derived tolerance instead."
            ),
        )
    with col5:
        calibrate = st.checkbox("Include spatial calibration", value=True)
        microns_per_pixel = (
            st.number_input(
                "Microns per pixel", min_value=0.001, value=0.325, step=0.01, format="%.3f"
            )
            if calibrate
            else None
        )

    run_clicked = st.button("Run validation", type="primary", key="run_validation_btn")

    return {
        "n_cells": int(n_cells),
        "image_size": int(image_size),
        "noise_std": float(noise_std),
        "microns_per_pixel": microns_per_pixel,
        "seed": int(seed),
        "run_clicked": run_clicked,
    }


def render_validation_report(report_df, overall_passed: bool, title: str) -> None:
    """Render one validation report as a comparison table with a pass/fail banner.

    Args:
        report_df: DataFrame from ``validation.report_to_dataframe``.
        overall_passed: Whether every metric in this report passed.
        title: Section heading (e.g. "Measurement pipeline").
    """
    st.markdown(f"**{title}**")
    if overall_passed:
        st.success("PASSED -- all metrics within tolerance.")
    else:
        st.error("FAILED -- one or more metrics exceeded tolerance. See table below.")
    st.dataframe(report_df, width="stretch")


def render_full_pipeline_result(result: dict, label: str = "Cellpose-SAM") -> None:
    """Render a best-effort full-pipeline (real segmentation model +
    measurement) validation result.

    Args:
        result: Dict from ``validation.validate_full_pipeline`` or
            ``validation.validate_vitaminp_mif_pipeline``.
        label: Which backend this result is for, used in all messages
            (e.g. ``"Cellpose-SAM"`` or ``"VitaminP (MIF)"``).
    """
    st.markdown(f"**Full pipeline ({label} segmentation + measurement)**")
    if not result.get("available"):
        st.info(
            f"Skipped: {label} could not be run in this environment "
            f"({result.get('reason', 'unknown reason')}). This does not "
            "affect the measurement-pipeline validation above, which "
            f"does not depend on {label}."
        )
        return
    if result["passed"]:
        st.success(
            f"PASSED -- {label} detected {result['detected_count']} "
            f"cell(s), matching the known {result['ground_truth_count']} "
            f"within tolerance (error: {result['count_error']})."
        )
    else:
        st.error(
            f"FAILED -- {label} detected {result['detected_count']} "
            f"cell(s) vs. {result['ground_truth_count']} known "
            f"(error: {result['count_error']})."
        )
