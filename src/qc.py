"""
qc.py
-----
Quality-control operations for editing a Cellpose label mask after
segmentation: deleting, merging, and splitting objects; manually adding
a new object; and excluding objects by edge-touching or area
thresholds.

Every function here is pure -- it takes a mask (and simple parameters)
and returns a *new* mask, never mutating its input in place. This is
what lets the caller keep the original segmentation around unchanged
and always revert to it.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import disk
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def delete_objects(mask: np.ndarray, cell_ids) -> np.ndarray:
    """Remove the given cell IDs from the mask (set their pixels to 0).

    Args:
        mask: Integer label mask.
        cell_ids: Iterable of label values to delete.

    Returns:
        A new mask with the specified objects removed.
    """
    edited = mask.copy()
    for cid in cell_ids:
        edited[edited == cid] = 0
    return edited


def merge_objects(mask: np.ndarray, cell_ids) -> np.ndarray:
    """Merge two or more objects into a single object.

    The merged object keeps the smallest of the given cell IDs; the
    others' pixels are relabeled to that ID.

    Args:
        mask: Integer label mask.
        cell_ids: Iterable of 2+ label values to merge together.

    Returns:
        A new mask with the specified objects merged. Unchanged (a
        copy) if fewer than 2 IDs are given.
    """
    cell_ids = list(cell_ids)
    if len(cell_ids) < 2:
        return mask.copy()

    edited = mask.copy()
    target_id = min(cell_ids)
    for cid in cell_ids:
        if cid != target_id:
            edited[edited == cid] = target_id
    return edited


def split_object(mask: np.ndarray, cell_id: int, min_distance: int = 10) -> np.ndarray:
    """Attempt to split one object into multiple pieces via watershed.

    Uses a distance-transform + local-maxima watershed on just the
    object's own binary footprint -- a standard, practical way to
    separate touching/merged roughly-convex objects (e.g. two nuclei
    segmented as one blob) without requiring the user to manually draw
    a dividing line.

    Args:
        mask: Integer label mask.
        cell_id: The object to attempt to split.
        min_distance: Minimum distance (pixels) required between two
            split centers; smaller values produce more aggressive
            (more numerous) splitting.

    Returns:
        A new mask. If the object could be split into 2+ pieces, one
        piece keeps ``cell_id`` and the rest get fresh IDs
        (``max(mask) + 1``, ``+2``, ...). If splitting was not possible
        (e.g. the object is too small or no separate peaks were found
        at this sensitivity), an unchanged copy of ``mask`` is
        returned -- callers should compare cell counts before/after to
        detect this no-op case.
    """
    edited = mask.copy()
    obj_mask = mask == cell_id
    if not np.any(obj_mask):
        return edited

    distance = ndi.distance_transform_edt(obj_mask)
    coords = peak_local_max(distance, min_distance=min_distance, labels=obj_mask)
    if len(coords) < 2:
        return edited

    markers = np.zeros(mask.shape, dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i

    local_labels = watershed(-distance, markers, mask=obj_mask)

    next_id = int(mask.max()) + 1
    for piece in range(1, int(local_labels.max()) + 1):
        piece_mask = local_labels == piece
        if not np.any(piece_mask):
            continue
        if piece == 1:
            edited[piece_mask] = cell_id
        else:
            edited[piece_mask] = next_id
            next_id += 1
    return edited


def add_object(mask: np.ndarray, center_x: int, center_y: int, radius: int) -> np.ndarray:
    """Manually add a new circular object to the mask.

    Args:
        mask: Integer label mask.
        center_x: Column (x) pixel coordinate of the new object's center.
        center_y: Row (y) pixel coordinate of the new object's center.
        radius: Radius in pixels.

    Returns:
        A new mask with the added object, assigned a fresh ID
        (``max(mask) + 1``). Pixels already belonging to another object
        are left untouched -- the new object never overwrites existing
        objects.
    """
    edited = mask.copy()
    new_id = int(mask.max()) + 1
    rr, cc = disk((center_y, center_x), radius, shape=mask.shape)
    free = edited[rr, cc] == 0
    edited[rr[free], cc[free]] = new_id
    return edited


def exclude_edge_objects(mask: np.ndarray) -> np.ndarray:
    """Remove every object that touches any edge of the image.

    Args:
        mask: Integer label mask.

    Returns:
        A new mask with edge-touching objects removed.
    """
    edited = mask.copy()
    edge_labels = (
        set(np.unique(mask[0, :]))
        | set(np.unique(mask[-1, :]))
        | set(np.unique(mask[:, 0]))
        | set(np.unique(mask[:, -1]))
    )
    edge_labels.discard(0)
    for lbl in edge_labels:
        edited[edited == lbl] = 0
    return edited


def exclude_by_area(
    mask: np.ndarray, min_area: Optional[float] = None, max_area: Optional[float] = None
) -> np.ndarray:
    """Remove objects whose pixel area falls outside [min_area, max_area].

    Args:
        mask: Integer label mask.
        min_area: Minimum allowed area in pixels (inclusive); objects
            smaller than this are removed. ``None`` disables this filter.
        max_area: Maximum allowed area in pixels (inclusive); objects
            larger than this are removed. ``None`` disables this filter.

    Returns:
        A new mask with out-of-range objects removed. Unchanged (a
        copy) if both thresholds are ``None``.
    """
    if min_area is None and max_area is None:
        return mask.copy()

    edited = mask.copy()
    labels, counts = np.unique(mask, return_counts=True)
    for lbl, count in zip(labels, counts):
        if lbl == 0:
            continue
        too_small = min_area is not None and count < min_area
        too_large = max_area is not None and count > max_area
        if too_small or too_large:
            edited[edited == lbl] = 0
    return edited
