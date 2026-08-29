"""
vitaminp_backend.py
--------------------
Optional second segmentation backend: VitaminP, a vision-transformer
model for whole-cell segmentation, used two ways in this app:

1. H&E histology: whole-cell segmentation directly from routine
   hematoxylin & eosin brightfield images (VitaminP's headline
   capability -- it learns cytoplasmic boundaries from paired H&E/mIF
   training data, so no immunofluorescence is needed at inference
   time).
2. Multiplex immunofluorescence (MIF): an alternative to Cellpose-SAM
   for multi-channel fluorescence images, using a designated nuclear
   channel plus one or more membrane channels.

VitaminP (https://github.com/idso-fa1-pathology/VitaminP, MIT license)
is installed via ``pip install vitaminp`` and downloads pretrained
weights from Hugging Face Hub on first use, exactly like Cellpose-SAM
-- so the same "gracefully unavailable without network access" pattern
from segmentation.py applies here too.

Architecturally, this module's job is narrow: turn the app's in-memory
image data into whatever VitaminP's ``WSIPredictor`` needs (it is a
disk-file-oriented, whole-slide-image API), and turn its returned cell
contours back into the integer label mask the rest of this
application already knows how to work with. Everything downstream
(measurements, calibration, marker thresholds, phenotypes, spatial
analysis, QC, export, project save/load) operates on a plain label
mask plus named channel arrays -- it does not care which backend
produced the mask, so none of that code needs to change to support
VitaminP.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import tempfile
from typing import Optional

import cv2
import numpy as np
import tifffile

HE_MODEL_TYPES = ["flex", "syn"]  # 'dual' needs paired H&E+MIF input, not plain H&E
MIF_MODEL_TYPES = ["flex"]  # the documented / supported single-modality MIF path
HE_BRANCHES = ["he_nuclei", "he_cell"]
MIF_BRANCHES = ["mif_nuclei", "mif_cell"]

DEFAULT_TARGET_MPP = 0.25  # VitaminP's own default; used when the app has no calibration


class VitaminPUnavailableError(Exception):
    """Raised when VitaminP cannot be loaded or run in this environment."""


def is_vitaminp_available() -> tuple:
    """Check whether VitaminP can actually be imported and used.

    Checked in two stages, since the base ``vitaminp`` package can
    import successfully while its ``inference`` submodule (needed for
    ``WSIPredictor``) fails separately if the optional ``openslide-bin``
    / ``shapely`` dependencies aren't installed.

    Returns:
        ``(available, message)``: ``message`` is empty if available,
        otherwise a human-readable explanation of what's missing.
    """
    try:
        import vitaminp  # noqa: F401
    except ImportError as exc:
        return False, f"The 'vitaminp' package is not installed ({exc}). Install with: pip install vitaminp"

    try:
        from vitaminp.inference import WSIPredictor, ChannelConfig  # noqa: F401
    except ImportError as exc:
        return False, (
            f"VitaminP's inference engine is missing a dependency ({exc}). "
            "Install with: pip install openslide-bin shapely"
        )

    return True, ""


def load_vitaminp_model(model_type: str, device: str = "cpu"):
    """Load a pretrained VitaminP model.

    Args:
        model_type: One of ``"flex"``, ``"dual"``, ``"syn"``.
        device: ``"cuda"`` or ``"cpu"``.

    Returns:
        The loaded model (in eval mode), ready to pass to
        ``vitaminp.inference.WSIPredictor``.

    Raises:
        VitaminPUnavailableError: if the model can't be loaded (e.g. no
            network access to download pretrained weights on first use).
    """
    available, message = is_vitaminp_available()
    if not available:
        raise VitaminPUnavailableError(message)

    import vitaminp

    try:
        return vitaminp.load_model(model_type, device=device)
    except Exception as exc:
        raise VitaminPUnavailableError(
            f"Failed to load the VitaminP '{model_type}' pretrained model. "
            f"This usually means the weights could not be downloaded (check "
            f"internet access). Original error: {exc}"
        ) from exc


@dataclasses.dataclass
class VitaminPSegmentationResult:
    """Result of running VitaminP on a single image.

    Attributes:
        masks: Integer label image, same (Y, X) shape as the input,
            where 0 = background and each cell has a unique positive
            integer id -- built from VitaminP's returned cell contours,
            in the same format ``segmentation.SegmentationResult``
            uses, so the rest of the app treats it identically
            regardless of which backend produced it.
        n_cells: Total number of segmented cells.
        branch_results: Raw per-branch results dict from VitaminP
            (kept for debugging / potential future use, e.g. separate
            nuclei vs. whole-cell masks).
    """

    masks: np.ndarray
    n_cells: int
    branch_results: dict


def _instances_to_label_mask(instances: dict, shape: tuple) -> np.ndarray:
    """Rasterize VitaminP's per-cell contours into an integer label mask.

    This is the core, pure conversion this module is responsible for:
    VitaminP returns each detected cell as a polygon contour (an (N, 2)
    array of [x, y] pixel coordinates, in the same coordinate space and
    orientation OpenCV's contour functions use); this fills each
    contour with a unique positive integer label, matching the
    ``skimage``-style label masks the rest of this application expects.

    Args:
        instances: ``{instance_id: {"contour": array, ...}}`` as
            returned in ``WSIPredictor.predict(...)[branch]["instances"]``.
            Cells are relabeled 1..N in iteration order -- the original
            ``instance_id`` values are not necessarily contiguous after
            overlap-cleaning, so they aren't reused directly.
        shape: (height, width) of the output mask.

    Returns:
        Integer label mask of the given shape (``int32``).
    """
    mask = np.zeros(shape, dtype=np.int32)
    next_id = 1
    for inst_data in instances.values():
        contour = np.asarray(inst_data["contour"])
        if contour.ndim != 2 or contour.shape[0] < 3:
            continue  # degenerate polygon (fewer than 3 points); skip
        contour_cv = contour.reshape(-1, 1, 2).astype(np.int32)
        cv2.fillPoly(mask, [contour_cv], color=next_id)
        next_id += 1
    return mask


def _run_predict(
    model,
    device: str,
    wsi_path: str,
    branch: str,
    target_mpp: Optional[float],
    detection_threshold: float,
    min_area_um: float,
    mif_channel_config=None,
) -> dict:
    """Shared plumbing: build a WSIPredictor and run it on one image file.

    Args:
        model: A loaded VitaminP model (see ``load_vitaminp_model``).
        device: ``"cuda"`` or ``"cpu"``.
        wsi_path: Path to the (temporary) image file to segment.
        branch: One of the ``HE_BRANCHES``/``MIF_BRANCHES`` values.
        target_mpp: Microns per pixel, or ``None`` to use VitaminP's
            own default (:data:`DEFAULT_TARGET_MPP`).
        detection_threshold: Cell-probability threshold (0-1); higher
            = fewer, more confident detections.
        min_area_um: Minimum object area in µm² to keep.
        mif_channel_config: A ``vitaminp.inference.ChannelConfig``, for
            MIF branches only.

    Returns:
        ``predictor.predict(...)``'s result dict for ``branch`` (i.e.
        ``all_results[branch]``).
    """
    from vitaminp.inference import WSIPredictor

    mpp = target_mpp if target_mpp else DEFAULT_TARGET_MPP

    predictor = WSIPredictor(
        model=model,
        device=device,
        target_mpp=mpp,
        batch_size=1,
        mif_channel_config=mif_channel_config,
    )

    with tempfile.TemporaryDirectory(prefix="vitaminp_out_") as output_dir:
        try:
            all_results = predictor.predict(
                wsi_path=wsi_path,
                output_dir=output_dir,
                branch=branch,
                detection_threshold=detection_threshold,
                min_area_um=min_area_um,
                mpp_override=target_mpp,
                save_masks=False,
                save_json=False,
                save_geojson=False,
                save_csv=False,
                save_visualization=False,
                save_parquet=False,
            )
        except Exception as exc:
            raise VitaminPUnavailableError(f"VitaminP segmentation failed: {exc}") from exc

    return all_results[branch]


def run_he_segmentation(
    model,
    rgb_image: np.ndarray,
    branch: str = "he_cell",
    device: str = "cpu",
    target_mpp: Optional[float] = None,
    detection_threshold: float = 0.5,
    min_area_um: float = 3.0,
) -> VitaminPSegmentationResult:
    """Segment a single H&E histology image with VitaminP.

    Args:
        model: A loaded VitaminP model (``load_vitaminp_model(...)``,
            with ``model_type`` one of :data:`HE_MODEL_TYPES`).
        rgb_image: uint8 RGB image (H, W, 3) -- a full H&E field of
            view, not a single fluorescence channel.
        branch: ``"he_nuclei"`` (nuclei only) or ``"he_cell"`` (whole
            cell, the more commonly useful choice).
        device: ``"cuda"`` or ``"cpu"``.
        target_mpp: Microns per pixel, if known (improves accuracy).
        detection_threshold: Cell-probability threshold (0-1).
        min_area_um: Minimum object area in µm² to keep.

    Returns:
        A :class:`VitaminPSegmentationResult`.

    Raises:
        VitaminPUnavailableError: if segmentation could not be run.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"H&E segmentation expects an (H, W, 3) RGB image, got shape {rgb_image.shape}")

    rgb_uint8 = rgb_image if rgb_image.dtype == np.uint8 else _to_uint8(rgb_image)
    shape = rgb_uint8.shape[:2]

    tmp_dir = tempfile.mkdtemp(prefix="vitaminp_in_")
    try:
        image_path = os.path.join(tmp_dir, "he_image.png")
        # PNG (not TIFF) so the image is read via VitaminP's
        # SimpleImageReader -- a deterministic, non-pyramidal path with
        # no dependency on OpenSlide's WSI-format detection.
        bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
        cv2.imwrite(image_path, bgr)

        branch_result = _run_predict(
            model,
            device,
            image_path,
            branch,
            target_mpp,
            detection_threshold,
            min_area_um,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    mask = _instances_to_label_mask(branch_result["instances"], shape)
    return VitaminPSegmentationResult(
        masks=mask, n_cells=int(mask.max()), branch_results={branch: branch_result}
    )


def run_mif_segmentation(
    model,
    nuclear_image: np.ndarray,
    membrane_images: list,
    branch: str = "mif_cell",
    device: str = "cpu",
    target_mpp: Optional[float] = None,
    detection_threshold: float = 0.5,
    min_area_um: float = 3.0,
) -> VitaminPSegmentationResult:
    """Segment a multiplex immunofluorescence (MIF) image with VitaminP.

    Args:
        model: A loaded VitaminP model (``load_vitaminp_model(...)``,
            with ``model_type`` one of :data:`MIF_MODEL_TYPES`).
        nuclear_image: 2D array, the nuclear-marker channel (e.g. DAPI).
        membrane_images: List of 2D arrays, one or more membrane/
            cytoplasm-marker channels.
        branch: ``"mif_nuclei"`` or ``"mif_cell"``.
        device: ``"cuda"`` or ``"cpu"``.
        target_mpp: Microns per pixel, if known.
        detection_threshold: Cell-probability threshold (0-1).
        min_area_um: Minimum object area in µm² to keep.

    Returns:
        A :class:`VitaminPSegmentationResult`.

    Raises:
        VitaminPUnavailableError: if segmentation could not be run.
    """
    from vitaminp.inference import ChannelConfig

    if nuclear_image.ndim != 2:
        raise ValueError(f"nuclear_image must be 2D, got shape {nuclear_image.shape}")
    for m in membrane_images:
        if m.shape != nuclear_image.shape:
            raise ValueError("All membrane channel(s) must match the nuclear channel's shape.")

    shape = nuclear_image.shape
    # Nuclear channel is always placed first (index 0); membrane
    # channel(s) follow, at indices 1..N -- this mapping is entirely
    # internal to this function, so it never depends on wherever these
    # channels originally lived in the caller's multi-channel image.
    stack = np.stack([nuclear_image] + list(membrane_images), axis=0)
    channel_config = ChannelConfig(
        nuclear_channel=0,
        membrane_channel=list(range(1, stack.shape[0])),
    )

    tmp_dir = tempfile.mkdtemp(prefix="vitaminp_in_")
    try:
        image_path = os.path.join(tmp_dir, "mif_image.tif")
        tifffile.imwrite(image_path, stack)

        branch_result = _run_predict(
            model,
            device,
            image_path,
            branch,
            target_mpp,
            detection_threshold,
            min_area_um,
            mif_channel_config=channel_config,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    mask = _instances_to_label_mask(branch_result["instances"], shape)
    return VitaminPSegmentationResult(
        masks=mask, n_cells=int(mask.max()), branch_results={branch: branch_result}
    )


def extract_he_stain_channels(rgb_image: np.ndarray) -> dict:
    """Decompose an H&E RGB image into Hematoxylin and Eosin stain channels.

    H&E images don't have independent fluorescence channels the way
    multiplex images do, but color deconvolution recovers two
    meaningful, independently-quantifiable optical-density channels:
    Hematoxylin (stains nuclei) and Eosin (stains cytoplasm/ECM). This
    lets the app's existing marker-threshold/phenotype/intensity
    pipeline apply meaningfully to H&E workflows too, instead of only
    producing a mask with nothing to measure.

    Args:
        rgb_image: RGB image (H, W, 3), any numeric dtype.

    Returns:
        ``{"Hematoxylin": array, "Eosin": array}``, each the same (H, W)
        shape as the input, in optical-density units (not rescaled or
        clipped -- safe to use directly as a measurement channel).
    """
    from skimage.color import rgb2hed

    rgb_float = rgb_image.astype(np.float64)
    if rgb_float.max() > 1.0:
        rgb_float = rgb_float / 255.0
    hed = rgb2hed(rgb_float)
    return {"Hematoxylin": hed[:, :, 0], "Eosin": hed[:, :, 1]}


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Rescale an arbitrary-range image to uint8 (min-max), for display
    or for feeding to VitaminP's H&E path, which expects standard
    8-bit RGB. Never used on data that also needs to be measured for
    fluorescence intensity -- see image_io.to_uint8 for that
    same invariant elsewhere in this app."""
    image = image.astype(np.float64)
    lo, hi = image.min(), image.max()
    if hi <= lo:
        return np.zeros_like(image, dtype=np.uint8)
    scaled = (image - lo) / (hi - lo) * 255.0
    return scaled.astype(np.uint8)
