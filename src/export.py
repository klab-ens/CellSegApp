"""
export.py
---------
Serializes segmentation results to downloadable byte buffers so they can
be wired directly into ``st.download_button``:
    * Label masks -> TIFF (tifffile), single-page or multi-page (batch)
    * Overlay images -> PNG (OpenCV) or TIFF (tifffile)
    * Per-cell / summary tables -> CSV (pandas)
    * Analysis manifest (parameters + software versions, for
      reproducibility) -> JSON
"""

from __future__ import annotations

import datetime
import io
import json

import cv2
import numpy as np
import pandas as pd
import tifffile

from src import __version__ as APP_VERSION


def mask_to_tiff_bytes(mask: np.ndarray) -> bytes:
    """Serialize a label mask to TIFF bytes.

    Args:
        mask: Integer label image.

    Returns:
        Raw TIFF file bytes, suitable for a download button.
    """
    buffer = io.BytesIO()
    # Use the smallest safe unsigned integer dtype for compact files.
    safe_mask = mask.astype(np.uint16) if mask.max() < 65536 else mask.astype(np.uint32)
    tifffile.imwrite(buffer, safe_mask)
    return buffer.getvalue()


def masks_to_multipage_tiff_bytes(masks: list) -> bytes:
    """Serialize multiple label masks to one multi-page TIFF (batch mode).

    Pages may have different (height, width) -- unlike
    ``tifffile.imwrite`` on a single stacked array, this does not
    require every image in the batch to share the same dimensions.

    Args:
        masks: List of integer label-image arrays, one per image.

    Returns:
        Raw multi-page TIFF file bytes.
    """
    buffer = io.BytesIO()
    with tifffile.TiffWriter(buffer) as writer:
        for mask in masks:
            safe_mask = mask.astype(np.uint16) if mask.max() < 65536 else mask.astype(np.uint32)
            writer.write(safe_mask)
    return buffer.getvalue()


def measurements_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a measurements DataFrame to CSV bytes.

    Args:
        df: Any DataFrame (per-cell measurements, an image-level
            summary, phenotype statistics, spatial measurements, or
            metadata) -- this function is deliberately generic.

    Returns:
        UTF-8 encoded CSV bytes.
    """
    return df.to_csv(index=False).encode("utf-8")


def image_to_png_bytes(image_rgb: np.ndarray) -> bytes:
    """Serialize an RGB uint8 image to PNG bytes.

    Args:
        image_rgb: uint8 RGB image (Y, X, 3).

    Returns:
        PNG-encoded bytes.
    """
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    success, buffer = cv2.imencode(".png", bgr)
    if not success:
        raise ValueError("Failed to encode image as PNG.")
    return buffer.tobytes()


def image_to_tiff_bytes(image_rgb: np.ndarray) -> bytes:
    """Serialize an RGB uint8 image (e.g. a segmentation overlay) to TIFF bytes.

    Args:
        image_rgb: uint8 RGB image (Y, X, 3).

    Returns:
        Raw TIFF file bytes.
    """
    buffer = io.BytesIO()
    tifffile.imwrite(buffer, image_rgb, photometric="rgb")
    return buffer.getvalue()


def images_to_multipage_tiff_bytes(images: list) -> bytes:
    """Serialize multiple RGB overlay images to one multi-page TIFF (batch mode).

    Args:
        images: List of uint8 RGB image arrays, one per source image.

    Returns:
        Raw multi-page TIFF file bytes.
    """
    buffer = io.BytesIO()
    with tifffile.TiffWriter(buffer) as writer:
        for image in images:
            writer.write(image, photometric="rgb")
    return buffer.getvalue()


def _get_cellpose_version() -> str:
    """Best-effort lookup of the installed Cellpose version string."""
    try:
        import cellpose

        return str(getattr(cellpose, "version", "unknown"))
    except Exception:
        return "not installed"


def json_safe(value):
    """Recursively convert numpy/pandas scalar types to native Python
    types (and NaN -> None) so a structure can be safely passed to
    ``json.dumps`` and produce strictly valid JSON."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def build_analysis_manifest(
    params_used: dict = None,
    calibration: dict = None,
    marker_thresholds: dict = None,
    phenotype_defs: list = None,
    spatial_defs: list = None,
    n_images: int = 1,
    source_filenames: list = None,
) -> dict:
    """Build a comprehensive analysis manifest for scientific reproducibility.

    Captures everything needed to understand or reproduce an analysis:
    software/library versions, the exact segmentation model and
    parameters used, spatial calibration, every marker's positivity
    threshold, and every defined phenotype/spatial-analysis
    combination -- plus a timestamp recording when the analysis was run.

    Args:
        params_used: Segmentation parameters dict (``model_name``,
            ``channel_index``, ``use_gpu``, ``diameter``,
            ``flow_threshold``, ``cellprob_threshold``), as returned by
            ``ui.render_segmentation_controls``.
        calibration: Calibration dict (``microns_per_pixel``,
            ``source``), as returned by
            ``ui.render_calibration_controls``.
        marker_thresholds: ``{marker_name: threshold_value}`` for every
            marker classified in this analysis.
        phenotype_defs: List of phenotype dicts (``label``,
            ``constraints``) as defined via the phenotype builder.
        spatial_defs: List of spatial analysis dicts (``label_a``,
            ``label_b``, ``thresholds``) as defined via the spatial
            analysis form.
        n_images: Number of images included in this analysis.
        source_filenames: Filenames of every image included.

    Returns:
        A JSON-serializable dict recording the full analysis provenance.
    """
    params_used = params_used or {}
    calibration = calibration or {}

    manifest = {
        "analysis_date": datetime.datetime.now().isoformat(timespec="seconds"),
        "software_version": APP_VERSION,
        "cellpose_version": _get_cellpose_version(),
        "n_images_analyzed": n_images,
        "source_filenames": source_filenames or [],
        "segmentation_parameters": {
            "model": params_used.get("model_name"),
            "channel_index": params_used.get("channel_index"),
            "use_gpu": params_used.get("use_gpu"),
            "diameter": params_used.get("diameter")
            if params_used.get("diameter") is not None
            else "auto",
            "flow_threshold": params_used.get("flow_threshold"),
            "cellprob_threshold": params_used.get("cellprob_threshold"),
        },
        "pixel_calibration": {
            "microns_per_pixel": calibration.get("microns_per_pixel"),
            "source": calibration.get("source"),
        },
        "marker_positivity_thresholds": marker_thresholds or {},
        "phenotype_definitions": [
            {"label": p["label"], "constraints": p["constraints"]} for p in (phenotype_defs or [])
        ],
        "spatial_analysis_definitions": [
            {
                "phenotype_a": a["label_a"],
                "phenotype_b": a["label_b"],
                "distance_thresholds": a["thresholds"],
            }
            for a in (spatial_defs or [])
        ],
    }
    return json_safe(manifest)


def manifest_to_json_bytes(manifest: dict) -> bytes:
    """Serialize an analysis manifest dict to indented, UTF-8 JSON bytes."""
    return json.dumps(manifest, indent=2, default=str).encode("utf-8")
