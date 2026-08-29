"""
image_io.py
-----------
Handles loading of microscopy images from user uploads.

Supports:
    * Standard 8-bit images: PNG, JPEG
    * TIFF / multi-page / multi-channel TIFF (via tifffile)

The module normalizes every loaded image into a common in-memory
representation (:class:`LoadedImage`) so the rest of the application
does not need to know how the pixels originally arrived on disk.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import tifffile
from PIL import Image

# File extensions we accept in the Streamlit uploader widget.
SUPPORTED_EXTENSIONS = ["png", "jpg", "jpeg", "tif", "tiff"]


@dataclass
class LoadedImage:
    """Container describing an image that has been loaded from disk.

    Attributes:
        data: The raw pixel array. Can be 2D (Y, X), 3D (Y, X, C) for an
            RGB/multi-channel image, or 3D (C, Y, X) depending on
            ``channel_axis``.
        filename: Original filename, kept for display/export purposes.
        channel_axis: Which axis of ``data`` indexes channels, or ``None``
            if the image is single-channel (grayscale).
        n_channels: Number of channels available (1 if single-channel).
        is_multichannel: Convenience flag, ``n_channels > 1``.
        dtype: Original numpy dtype of the loaded pixels.
        pixel_size_um: Auto-detected physical pixel size in microns per
            pixel, or ``None`` if no calibration metadata was found
            (only ever populated for TIFF files).
        pixel_size_source: Human-readable description of where
            ``pixel_size_um`` was detected (e.g. "ImageJ metadata"), or
            ``None`` if nothing was detected.
    """

    data: np.ndarray
    filename: str
    channel_axis: Optional[int] = None
    n_channels: int = 1
    is_multichannel: bool = False
    dtype: np.dtype = field(default_factory=lambda: np.dtype("uint8"))
    pixel_size_um: Optional[float] = None
    pixel_size_source: Optional[str] = None


def _extension(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def load_image(uploaded_file) -> LoadedImage:
    """Load an uploaded Streamlit file into a :class:`LoadedImage`.

    Args:
        uploaded_file: A Streamlit ``UploadedFile`` object (has ``.name``
            and behaves like a file handle) or a plain path string.

    Returns:
        LoadedImage: normalized image container.

    Raises:
        ValueError: if the file extension is not supported or the file
            cannot be parsed.
    """
    filename = getattr(uploaded_file, "name", str(uploaded_file))
    ext = _extension(filename)

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '.{ext}'. "
            f"Supported types: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    if hasattr(uploaded_file, "seek"):
        # Defensive: makes it safe to call load_image() more than once
        # on the same UploadedFile across reruns (e.g. batch processing
        # re-reads the same uploaded files every script rerun) without
        # silently getting empty bytes from an already-exhausted stream.
        uploaded_file.seek(0)
    raw_bytes = uploaded_file.read() if hasattr(uploaded_file, "read") else None

    if ext in ("tif", "tiff"):
        return _load_tiff(raw_bytes, filename)
    else:
        return _load_standard_image(raw_bytes, filename)


def _load_standard_image(raw_bytes: bytes, filename: str) -> LoadedImage:
    """Load a PNG/JPEG image using Pillow."""
    img = Image.open(io.BytesIO(raw_bytes))
    img.load()

    # Preserve grayscale images as single channel; convert palette images.
    if img.mode in ("P",):
        img = img.convert("RGB")

    arr = np.array(img)

    if arr.ndim == 2:
        # Pure grayscale image.
        return LoadedImage(
            data=arr,
            filename=filename,
            channel_axis=None,
            n_channels=1,
            is_multichannel=False,
            dtype=arr.dtype,
        )

    # Drop alpha channel if present (RGBA -> RGB) to keep channel semantics
    # simple for downstream segmentation/measurement code.
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]

    n_channels = arr.shape[-1] if arr.ndim == 3 else 1
    return LoadedImage(
        data=arr,
        filename=filename,
        channel_axis=-1 if arr.ndim == 3 else None,
        n_channels=n_channels,
        is_multichannel=n_channels > 1,
        dtype=arr.dtype,
    )


def _load_tiff(raw_bytes: bytes, filename: str) -> LoadedImage:
    """Load a (possibly multi-channel / multi-page) TIFF using tifffile."""
    with tifffile.TiffFile(io.BytesIO(raw_bytes)) as tif:
        arr = tif.asarray()
        pixel_size_um, pixel_size_source = detect_pixel_size_um(tif)
        imagej_metadata = tif.imagej_metadata

    arr = np.squeeze(arr)

    if arr.ndim == 2:
        return LoadedImage(
            data=arr,
            filename=filename,
            channel_axis=None,
            n_channels=1,
            is_multichannel=False,
            dtype=arr.dtype,
            pixel_size_um=pixel_size_um,
            pixel_size_source=pixel_size_source,
        )

    if arr.ndim == 3:
        # BUG FIX: a genuine single-channel Z-stack or time series (e.g.
        # 5 Z-slices of ONE fluorescence channel from a confocal scan)
        # has the exact same (small, Y, X) shape as a real multi-channel
        # image, so the shape-only heuristic below cannot tell them
        # apart -- it would otherwise treat each Z-slice as a separate
        # "channel", and the app would then let the user "measure
        # fluorescence" from those slices as if they were different
        # biological markers, silently corrupting every downstream
        # measurement. When ImageJ metadata explicitly confirms only 1
        # channel, trust that over the shape guess and max-project the
        # remaining axis away instead (mirroring the 4D case below).
        declared_channels = (
            imagej_metadata.get("channels", 1) if imagej_metadata else None
        )
        if declared_channels == 1:
            z_axis = _guess_channel_axis(arr)
            arr = arr.max(axis=z_axis)
            return LoadedImage(
                data=arr,
                filename=filename,
                channel_axis=None,
                n_channels=1,
                is_multichannel=False,
                dtype=arr.dtype,
                pixel_size_um=pixel_size_um,
                pixel_size_source=pixel_size_source,
            )

        channel_axis = _guess_channel_axis(arr)
        n_channels = arr.shape[channel_axis]
        return LoadedImage(
            data=arr,
            filename=filename,
            channel_axis=channel_axis,
            n_channels=n_channels,
            is_multichannel=n_channels > 1,
            dtype=arr.dtype,
            pixel_size_um=pixel_size_um,
            pixel_size_source=pixel_size_source,
        )

    if arr.ndim == 4:
        # Same fix as above: if ImageJ metadata confirms only 1 channel,
        # there is no channel axis at all -- both extra dimensions (e.g.
        # Z and T) are non-channel and should be collapsed by max
        # projection, assuming the two largest axes are the spatial
        # (Y, X) dimensions.
        declared_channels = (
            imagej_metadata.get("channels", 1) if imagej_metadata else None
        )
        if declared_channels == 1:
            spatial_axes = set(
                sorted(range(4), key=lambda ax: arr.shape[ax], reverse=True)[:2]
            )
            non_spatial_axes = sorted(set(range(4)) - spatial_axes, reverse=True)
            for ax in non_spatial_axes:
                arr = arr.max(axis=ax)
            return LoadedImage(
                data=arr,
                filename=filename,
                channel_axis=None,
                n_channels=1,
                is_multichannel=False,
                dtype=arr.dtype,
                pixel_size_um=pixel_size_um,
                pixel_size_source=pixel_size_source,
            )

        # e.g. (C, Z, Y, X) or (Z, C, Y, X) -- collapse Z by max projection
        # so the app has a simple 2D-per-channel image to work with.
        channel_axis = int(np.argmin(arr.shape))
        z_axes = [ax for ax in range(4) if ax != channel_axis]
        # Max-intensity project over the remaining non-spatial axis.
        z_axis = z_axes[0] if arr.shape[z_axes[0]] < arr.shape[z_axes[1]] else z_axes[1]
        arr = arr.max(axis=z_axis)
        channel_axis = 0 if channel_axis < z_axis else channel_axis - 1
        n_channels = arr.shape[channel_axis]
        return LoadedImage(
            data=arr,
            filename=filename,
            channel_axis=channel_axis,
            n_channels=n_channels,
            is_multichannel=n_channels > 1,
            dtype=arr.dtype,
            pixel_size_um=pixel_size_um,
            pixel_size_source=pixel_size_source,
        )

    raise ValueError(f"Unsupported TIFF array shape: {arr.shape}")


# ---------------------------------------------------------------------------
# Spatial calibration (pixel-size) metadata detection
# ---------------------------------------------------------------------------

# Conversion factors from various length units to microns.
_UNIT_TO_MICRONS = {
    "µm": 1.0,
    "um": 1.0,
    "micron": 1.0,
    "microns": 1.0,
    "micrometer": 1.0,
    "micrometre": 1.0,
    "nm": 0.001,
    "nanometer": 0.001,
    "mm": 1000.0,
    "millimeter": 1000.0,
    "cm": 10000.0,
    "centimeter": 10000.0,
    "m": 1_000_000.0,
    "meter": 1_000_000.0,
    "in": 25400.0,
    "inch": 25400.0,
    "inches": 25400.0,
}


def _rational_to_float(value) -> Optional[float]:
    """Convert a tifffile RATIONAL tag value (num, den) or float to float."""
    try:
        if isinstance(value, tuple) and len(value) == 2:
            num, den = value
            return float(num) / float(den) if den else None
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _pixel_size_from_imagej(tif: "tifffile.TiffFile") -> Optional[Tuple[float, str]]:
    """Detect pixel size from ImageJ-style TIFF metadata (unit + XResolution)."""
    ij_meta = tif.imagej_metadata
    if not ij_meta:
        return None

    unit = str(ij_meta.get("unit", "")).lower()
    if unit not in _UNIT_TO_MICRONS:
        return None

    try:
        xres_tag = tif.pages[0].tags.get("XResolution")
        if xres_tag is None:
            return None
        pixels_per_unit = _rational_to_float(xres_tag.value)
        if not pixels_per_unit or pixels_per_unit <= 0:
            return None
        microns_per_pixel = _UNIT_TO_MICRONS[unit] / pixels_per_unit
        return microns_per_pixel, "ImageJ metadata"
    except Exception:
        return None


def _pixel_size_from_ome(tif: "tifffile.TiffFile") -> Optional[Tuple[float, str]]:
    """Detect pixel size from OME-XML metadata (PhysicalSizeX attribute)."""
    ome_xml = tif.ome_metadata
    if not ome_xml:
        return None

    match = re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', ome_xml)
    if not match:
        return None

    try:
        value = float(match.group(1))
    except ValueError:
        return None

    unit_match = re.search(r'PhysicalSizeXUnit="([^"]+)"', ome_xml)
    unit = unit_match.group(1).lower() if unit_match else "µm"
    factor = _UNIT_TO_MICRONS.get(unit)
    if factor is None:
        return None

    return value * factor, "OME-XML metadata"


def _pixel_size_from_resolution_tags(tif: "tifffile.TiffFile") -> Optional[Tuple[float, str]]:
    """Detect pixel size from generic TIFF XResolution/ResolutionUnit tags."""
    try:
        tags = tif.pages[0].tags
        xres_tag = tags.get("XResolution")
        unit_tag = tags.get("ResolutionUnit")
        if xres_tag is None or unit_tag is None:
            return None

        pixels_per_unit = _rational_to_float(xres_tag.value)
        if not pixels_per_unit or pixels_per_unit <= 0:
            return None

        # ResolutionUnit: 1 = none/unspecified, 2 = inch, 3 = centimeter.
        unit_code = int(unit_tag.value)
        if unit_code == 2:
            microns_per_pixel = _UNIT_TO_MICRONS["inch"] / pixels_per_unit
        elif unit_code == 3:
            microns_per_pixel = _UNIT_TO_MICRONS["cm"] / pixels_per_unit
        else:
            return None

        return microns_per_pixel, "TIFF resolution tags"
    except Exception:
        return None


def detect_pixel_size_um(tif: "tifffile.TiffFile") -> Tuple[Optional[float], Optional[str]]:
    """Attempt to auto-detect physical pixel size (microns/pixel) from a TIFF.

    Tries, in order of preference: ImageJ metadata, OME-XML metadata,
    then generic TIFF resolution tags (assuming inch/cm units).

    Args:
        tif: An open ``tifffile.TiffFile`` handle.

    Returns:
        ``(microns_per_pixel, source_description)``, or ``(None, None)``
        if no usable pixel-size metadata could be found.
    """
    for detector in (
        _pixel_size_from_imagej,
        _pixel_size_from_ome,
        _pixel_size_from_resolution_tags,
    ):
        try:
            result = detector(tif)
        except Exception:
            result = None
        if result is not None:
            return result
    return None, None


def _guess_channel_axis(arr: np.ndarray) -> int:
    """Heuristically decide which axis of a 3D array holds channels.

    Microscopy TIFFs commonly store channels either first (C, Y, X) or
    last (Y, X, C). We assume the channel axis is whichever dimension is
    smallest (channel counts are typically 1-8, far smaller than image
    height/width), defaulting to the last axis in ambiguous cases.
    """
    shape = arr.shape
    smallest_axis = int(np.argmin(shape))
    # Only trust this heuristic if the smallest dimension is plausibly a
    # channel count (<= 8) and not itself a tiny image dimension.
    if shape[smallest_axis] <= 8 and shape[smallest_axis] != max(shape):
        return smallest_axis
    return -1 if smallest_axis != len(shape) - 1 else smallest_axis


def get_channel(image: LoadedImage, channel_index: int) -> np.ndarray:
    """Extract a single 2D channel from a (possibly multi-channel) image.

    Args:
        image: A LoadedImage as produced by :func:`load_image`.
        channel_index: Index of the channel to extract. Ignored for
            single-channel images.

    Returns:
        2D numpy array (Y, X) for the requested channel.
    """
    if not image.is_multichannel or image.channel_axis is None:
        return image.data

    return np.take(image.data, indices=channel_index, axis=image.channel_axis)


def to_uint8(image_2d: np.ndarray) -> np.ndarray:
    """Rescale an arbitrary-dtype 2D image to uint8 for display/segmentation.

    Uses min-max contrast stretching so 16-bit microscopy images (a common
    format) become visible without manual adjustment.
    """
    img = image_2d.astype(np.float32)
    img_min, img_max = np.nanmin(img), np.nanmax(img)
    if img_max <= img_min:
        return np.zeros_like(img, dtype=np.uint8)
    img = (img - img_min) / (img_max - img_min) * 255.0
    return img.clip(0, 255).astype(np.uint8)
