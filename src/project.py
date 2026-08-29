"""
project.py
----------
Save and reopen a full analysis project as a single, portable ZIP file
-- original images, segmentation masks, calibration/segmentation
parameters, marker thresholds, phenotype/spatial definitions, and
experimental metadata -- so an analysis can be revisited later without
repeating segmentation.

No database is required: a project is just a ZIP file with a simple,
documented internal layout:

    manifest.json                    -- all settings/parameters/definitions
    images/<filename>                -- original uploaded image bytes, as-is
    masks/<filename>.tif              -- current (possibly QC-edited) mask
    masks/<filename>__original.tif    -- original, pre-QC mask (for revert)
"""

from __future__ import annotations

import io
import json
import zipfile
from typing import Optional

import numpy as np
import tifffile

from src import __version__ as APP_VERSION

# Bumped if the internal ZIP layout ever changes incompatibly, so
# ``load_project`` can detect and refuse an unsupported older/newer
# project file rather than failing with a confusing error deep inside.
PROJECT_FORMAT_VERSION = 1

_ORIGINAL_SUFFIX = "__original.tif"


def _mask_to_tiff_bytes(mask: np.ndarray) -> bytes:
    buf = io.BytesIO()
    safe_mask = mask.astype(np.uint16) if mask.max() < 65536 else mask.astype(np.uint32)
    tifffile.imwrite(buf, safe_mask)
    return buf.getvalue()


def save_project(
    manifest: dict,
    images: dict,
    masks: dict,
    original_masks: Optional[dict] = None,
) -> bytes:
    """Package a full analysis project into a single ZIP file.

    Args:
        manifest: JSON-serializable dict of every setting, parameter,
            and definition to preserve (channel assignments, pixel
            calibration, segmentation parameters, marker thresholds,
            phenotype/spatial definitions, experimental metadata, and
            enough bookkeeping to know which image each applies to).
        images: ``{filename: raw_bytes}`` -- the original uploaded file
            content for every image in the project, unmodified.
        masks: ``{filename: mask_array}`` -- the current (possibly
            QC-edited) segmentation mask for each image.
        original_masks: Optional ``{filename: mask_array}`` -- the
            original, pre-QC mask for each image, so manual corrections
            remain revertible after reopening. Only written for images
            whose current mask actually differs from the original
            (otherwise storing it would be redundant).

    Returns:
        Raw ZIP file bytes, suitable for a download button.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        full_manifest = dict(manifest)
        full_manifest["project_format_version"] = PROJECT_FORMAT_VERSION
        full_manifest["app_version"] = APP_VERSION
        zf.writestr("manifest.json", json.dumps(full_manifest, indent=2, default=str))

        for filename, raw_bytes in images.items():
            zf.writestr(f"images/{filename}", raw_bytes)

        for filename, mask in masks.items():
            zf.writestr(f"masks/{filename}.tif", _mask_to_tiff_bytes(mask))

        for filename, mask in (original_masks or {}).items():
            zf.writestr(f"masks/{filename}{_ORIGINAL_SUFFIX}", _mask_to_tiff_bytes(mask))

    return buffer.getvalue()


class LoadedProject:
    """In-memory representation of a reopened project.

    Attributes:
        manifest: The saved settings/parameters/definitions dict.
        images: ``{filename: raw_bytes}`` for every image.
        masks: ``{filename: np.ndarray}`` -- current (possibly edited)
            mask for every image.
        original_masks: ``{filename: np.ndarray}`` -- original,
            pre-QC mask for every image that has one saved (falls back
            to the current mask for images with no manual corrections,
            so callers never need a default themselves).
    """

    def __init__(self, manifest: dict, images: dict, masks: dict, original_masks: dict):
        self.manifest = manifest
        self.images = images
        self.masks = masks
        self.original_masks = original_masks


def load_project(project_zip_bytes: bytes) -> LoadedProject:
    """Parse a project ZIP file back into its component pieces.

    Args:
        project_zip_bytes: Raw bytes of a project ZIP, as produced by
            :func:`save_project`.

    Returns:
        A populated :class:`LoadedProject`.

    Raises:
        ValueError: if the file is not a valid ZIP, has no
            ``manifest.json``, or was saved by an incompatible (newer)
            project format version.
    """
    try:
        zf = zipfile.ZipFile(io.BytesIO(project_zip_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"This is not a valid ZIP file: {exc}") from exc

    with zf:
        names = zf.namelist()
        if "manifest.json" not in names:
            raise ValueError(
                "This does not look like a valid project file "
                "(no manifest.json found)."
            )
        try:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Could not parse the project manifest: {exc}") from exc

        format_version = manifest.get("project_format_version")
        if format_version is not None and format_version > PROJECT_FORMAT_VERSION:
            raise ValueError(
                f"This project file uses format version {format_version}, "
                f"which is newer than this app supports "
                f"(version {PROJECT_FORMAT_VERSION}). Please update the app."
            )

        images: dict = {}
        masks: dict = {}
        original_masks: dict = {}

        for name in names:
            if name.startswith("images/") and not name.endswith("/"):
                filename = name[len("images/"):]
                images[filename] = zf.read(name)
            elif name.startswith("masks/") and name.endswith(_ORIGINAL_SUFFIX):
                filename = name[len("masks/"): -len(_ORIGINAL_SUFFIX)]
                original_masks[filename] = tifffile.imread(io.BytesIO(zf.read(name)))
            elif name.startswith("masks/") and name.endswith(".tif"):
                filename = name[len("masks/"): -len(".tif")]
                masks[filename] = tifffile.imread(io.BytesIO(zf.read(name)))

    # Any image without its own saved "original" mask simply never had
    # manual corrections applied -- its current mask *is* the original.
    for filename, mask in masks.items():
        original_masks.setdefault(filename, mask)

    return LoadedProject(manifest, images, masks, original_masks)
