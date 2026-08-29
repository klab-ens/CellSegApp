"""
visualization.py
-----------------
Turns raw segmentation masks into human-friendly images:
    * A randomly colored label map of the mask.
    * The original image with segmentation boundaries overlaid.

Built on scikit-image (for boundary detection / label coloring) and
OpenCV (for compositing), returning plain uint8 RGB numpy arrays that
Streamlit can display directly with ``st.image``.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.color import label2rgb
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries


def ensure_rgb(image_2d: np.ndarray) -> np.ndarray:
    """Convert a 2D grayscale uint8 image into a 3-channel RGB image."""
    if image_2d.ndim == 3:
        return image_2d
    return cv2.cvtColor(image_2d, cv2.COLOR_GRAY2RGB)


def colorize_mask(mask: np.ndarray, background_image: np.ndarray = None) -> np.ndarray:
    """Render a label mask as a colored image, one distinct color per cell.

    Args:
        mask: Integer label image (0 = background).
        background_image: Optional grayscale/RGB image to blend the
            colored labels on top of. If omitted, colors are drawn on
            black.

    Returns:
        uint8 RGB image, same (Y, X) shape as ``mask``.
    """
    if background_image is not None:
        bg = background_image
        if bg.ndim == 3 and bg.shape[-1] == 3:
            bg = cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY)
        colored = label2rgb(mask, image=bg, bg_label=0, alpha=0.5, image_alpha=1.0)
    else:
        colored = label2rgb(mask, bg_label=0)

    return (colored * 255).clip(0, 255).astype(np.uint8)


def create_boundary_overlay(
    image_2d: np.ndarray,
    mask: np.ndarray,
    boundary_color: tuple = (255, 0, 0),
    line_thickness: int = 1,
) -> np.ndarray:
    """Overlay segmentation boundaries on top of the original image.

    Args:
        image_2d: Original grayscale (or RGB) image.
        mask: Integer label image, same (Y, X) shape as ``image_2d``.
        boundary_color: RGB color for the boundary lines.
        line_thickness: Thickness (in pixels) to dilate the boundary
            lines for visibility.

    Returns:
        uint8 RGB image with boundaries drawn on the original image.
    """
    base = ensure_rgb(image_2d).copy()
    if base.dtype != np.uint8:
        base = base.astype(np.uint8)

    boundaries = find_boundaries(mask, mode="outer")

    if line_thickness > 1:
        kernel = np.ones((line_thickness, line_thickness), np.uint8)
        boundaries = cv2.dilate(boundaries.astype(np.uint8), kernel) > 0

    overlay = base.copy()
    overlay[boundaries] = boundary_color
    return overlay


def create_combined_overlay(
    image_2d: np.ndarray,
    mask: np.ndarray,
    boundary_color: tuple = (255, 0, 0),
    fill_alpha: float = 0.25,
) -> np.ndarray:
    """Overlay both filled (semi-transparent) masks and sharp boundaries.

    Args:
        image_2d: Original grayscale (or RGB) image.
        mask: Integer label image.
        boundary_color: RGB color for boundary lines.
        fill_alpha: Opacity of the colored cell fill (0 = invisible,
            1 = fully opaque).

    Returns:
        uint8 RGB composite image.
    """
    base = ensure_rgb(image_2d).astype(np.float32)
    colored = colorize_mask(mask).astype(np.float32)

    cell_pixels = mask > 0
    blended = base.copy()
    blended[cell_pixels] = (
        (1 - fill_alpha) * base[cell_pixels] + fill_alpha * colored[cell_pixels]
    )

    result = blended.clip(0, 255).astype(np.uint8)

    boundaries = find_boundaries(mask, mode="outer")
    result[boundaries] = boundary_color
    return result


def add_cell_id_labels(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    text_color: tuple = (255, 255, 0),
    font_scale: float = 0.4,
    thickness: int = 1,
) -> np.ndarray:
    """Draw each segmented object's numerical label at its centroid.

    Args:
        image_rgb: uint8 RGB image to draw on (e.g. an overlay produced
            by :func:`create_combined_overlay`). Not modified in place.
        mask: Integer label image, same (Y, X) shape as ``image_rgb``.
        text_color: RGB color for the ID text.
        font_scale: OpenCV font scale for the ID text.
        thickness: Text stroke thickness in pixels.

    Returns:
        A copy of ``image_rgb`` with each cell's numerical ID drawn at
        its centroid.
    """
    labeled = image_rgb.copy()
    if labeled.dtype != np.uint8:
        labeled = labeled.astype(np.uint8)

    for region in regionprops(mask):
        y, x = region.centroid
        text = str(region.label)
        (text_w, text_h), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        origin = (int(x - text_w / 2), int(y + text_h / 2))
        cv2.putText(
            labeled,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            thickness,
            lineType=cv2.LINE_AA,
        )

    return labeled
