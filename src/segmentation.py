"""
segmentation.py
----------------
Wraps Cellpose-SAM (Cellpose v4+) so the rest of the app never has to
touch the model API directly.

Cellpose-SAM is a large, GPU-friendly deep learning dependency. To keep
the rest of the application usable even in environments where torch /
cellpose are not (yet) installed, or the pretrained weights cannot be
downloaded (they are fetched from Hugging Face on first use), all
imports of ``cellpose`` are deferred to inside functions and wrapped
with clear, actionable error messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

DEFAULT_MODEL = "cpsam"

# Curated list of pretrained Cellpose models the UI lets the user pick
# from. "cpsam" is the Cellpose-SAM foundation model (recommended
# general-purpose default); the others are additional pretrained
# backbones shipped with Cellpose v4+.
AVAILABLE_MODELS = ["cpsam", "cpsam_v2", "cpdino", "cpdino-vitb"]


class SegmentationUnavailableError(RuntimeError):
    """Raised when Cellpose-SAM cannot be loaded or run."""


@dataclass
class SegmentationResult:
    """Result of running Cellpose-SAM on an image.

    Attributes:
        masks: Integer label image, same (Y, X) shape as the input, where
            0 = background and each cell has a unique positive integer id.
        n_cells: Total number of segmented cells (unique nonzero labels).
        flows: Always ``None``. Cellpose's raw flow/diagnostic outputs
            are large (several times the input image's size) and are
            not used anywhere in this application, so they are
            discarded immediately after segmentation to reduce peak
            memory usage -- this field is kept only so the result shape
            doesn't need to change if flow visualization is added later.
        diameter_used: The (estimated or user-specified) mean cell
            diameter in pixels used for this run.
    """

    masks: np.ndarray
    n_cells: int
    flows: Optional[list]
    diameter_used: Optional[float]


def is_cellpose_available() -> tuple[bool, str]:
    """Check whether cellpose + torch can be imported.

    Returns:
        (available, message) tuple. ``message`` explains why the import
        failed when ``available`` is False, otherwise it is empty.
    """
    try:
        import torch  # noqa: F401
        from cellpose import models  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        return False, (
            "Cellpose-SAM is not available in this environment "
            f"({exc.__class__.__name__}: {exc}). Install the dependencies "
            "listed in requirements.txt (this requires torch, which is a "
            "large download, and internet access to fetch pretrained "
            "weights on first use)."
        )
    return True, ""


def gpu_available() -> bool:
    """Check whether a usable GPU (CUDA or Apple MPS) is available to torch.

    Returns:
        True if torch is installed and reports an available GPU backend,
        False otherwise (including if torch itself is not installed).
    """
    try:
        import torch
    except Exception:
        return False

    try:
        if torch.cuda.is_available():
            return True
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return True
    except Exception:  # pragma: no cover - defensive against backend quirks
        return False

    return False


def load_model(use_gpu: bool = False, model_name: str = DEFAULT_MODEL):
    """Instantiate (and cache) the Cellpose-SAM model.

    This function performs network access on first call: Cellpose
    downloads pretrained weights to ``~/.cellpose/models`` if they are
    not already present.

    Args:
        use_gpu: Whether to run on GPU if one is available.
        model_name: Name of the pretrained Cellpose model to load.
            Defaults to the Cellpose-SAM ("cpsam") foundation model.

    Returns:
        A ``cellpose.models.CellposeModel`` instance.

    Raises:
        SegmentationUnavailableError: if cellpose/torch are not installed
            or the model weights could not be obtained.
    """
    available, message = is_cellpose_available()
    if not available:
        raise SegmentationUnavailableError(message)

    from cellpose import models

    try:
        model = models.CellposeModel(gpu=use_gpu, pretrained_model=model_name)
    except Exception as exc:
        raise SegmentationUnavailableError(
            "Failed to load the Cellpose-SAM pretrained model. This "
            "usually means the weights could not be downloaded (check "
            f"internet access). Original error: {exc}"
        ) from exc
    return model


def run_segmentation(
    model,
    image_2d: np.ndarray,
    diameter: Optional[float] = None,
    flow_threshold: float = 0.4,
    cellprob_threshold: float = 0.0,
) -> SegmentationResult:
    """Run Cellpose-SAM segmentation on a single 2D image.

    Args:
        model: A loaded model from :func:`load_model`.
        image_2d: 2D grayscale image (Y, X). Any numeric dtype is
            accepted; Cellpose handles its own internal normalization.
            This array is never modified -- see the defensive copy
            below.
        diameter: Expected mean cell diameter in pixels. If ``None``,
            Cellpose-SAM estimates it automatically.
        flow_threshold: Maximum allowed flow error per mask (higher =
            more permissive, more masks kept).
        cellprob_threshold: Pixel classified as "cell" if predicted cell
            probability exceeds this value (lower = more permissive).

    Returns:
        SegmentationResult with the labeled mask and cell count.

    Raises:
        SegmentationUnavailableError: if the model/backing libraries are
            unavailable.
    """
    if model is None:
        raise SegmentationUnavailableError("No Cellpose-SAM model has been loaded.")

    # BUG FIX: this same array is also used elsewhere as the raw
    # intensity source for fluorescence measurements, so it must never
    # be mutated by Cellpose's internal preprocessing. Cellpose's own
    # normalization step copies via `.astype(np.float32)` for any
    # non-float32 input, but if the caller passes an *already*
    # float32 image (a real, if less common, microscopy format),
    # that internal step becomes a no-op copy (`img if img.dtype ==
    # "float32" else ...`), after which in-place normalization could
    # silently corrupt the original array. Passing a defensive copy
    # here removes that risk entirely, regardless of dtype or any
    # future change to Cellpose's internal implementation.
    try:
        masks, flows, styles = model.eval(
            image_2d.copy(),
            diameter=diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
        )
    except Exception as exc:
        raise SegmentationUnavailableError(
            f"Cellpose-SAM segmentation failed: {exc}"
        ) from exc

    n_cells = count_cells(masks)
    return SegmentationResult(
        masks=masks,
        n_cells=n_cells,
        # BUG FIX: flows are large (typically several times the size of
        # the input image -- HSV flow, XY flow, cell probability, and
        # final pixel locations, all at full resolution) and are not
        # used anywhere in this application. Discarding them here
        # (rather than retaining them in the returned result, as before)
        # measurably reduces peak memory for every segmentation run,
        # which matters most for large microscopy images.
        flows=None,
        diameter_used=diameter,
    )


def count_cells(mask: np.ndarray) -> int:
    """Count the number of segmented objects in a label mask.

    Args:
        mask: Integer label image where 0 is background.

    Returns:
        Number of unique nonzero labels.
    """
    if mask is None:
        return 0
    unique_labels = np.unique(mask)
    return int(np.count_nonzero(unique_labels))
