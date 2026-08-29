"""
batch.py
--------
Orchestrates running the segmentation + measurement pipeline across
multiple uploaded images with one shared set of settings.

This module introduces no new segmentation or measurement logic of its
own -- it just loops over already-loaded images and calls the same,
already-tested functions from ``segmentation`` and ``measurements`` for
each one, tagging every cell with its source image filename so results
can be pooled into a single table.
"""

from __future__ import annotations

from typing import Callable, Optional

from src import image_io, measurements, segmentation


def process_batch(
    loaded_images: list,
    channel_index: int,
    model,
    diameter: Optional[float],
    flow_threshold: float,
    cellprob_threshold: float,
    extra_channel_indices: list,
    channel_names: list,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> list:
    """Run segmentation and base measurements across a batch of images.

    For each image: segments the chosen channel with Cellpose-SAM and
    computes per-cell morphology/intensity measurements, tagging every
    cell with its source image filename. Spatial calibration is
    applied per-image using that image's own auto-detected pixel size
    (if any); marker classification, phenotypes, and cross-image
    spatial analysis are deliberately *not* computed here -- they are
    applied afterward, uniformly, to the pooled results (so the same
    threshold/phenotype definitions apply identically across every
    image in the batch, exactly matching "select once, apply to all").

    Args:
        loaded_images: List of ``image_io.LoadedImage`` objects.
        channel_index: Which channel to segment, applied to every image.
        model: A loaded Cellpose model (see ``segmentation.load_model``).
        diameter: Expected cell diameter in pixels, or ``None`` to
            auto-estimate; applied uniformly to every image.
        flow_threshold: Cellpose-SAM flow threshold, applied uniformly.
        cellprob_threshold: Cellpose-SAM cell-probability threshold,
            applied uniformly.
        extra_channel_indices: Channel indices to measure fluorescence
            intensity from, applied uniformly to every image (indices
            beyond an individual image's channel count are skipped for
            that image only).
        channel_names: Biological names for each channel index,
            applied uniformly to every image.
        progress_callback: Optional ``callback(done, total, message)``
            invoked after each image finishes (success or failure), for
            progress reporting. On failure, ``message`` is prefixed
            with ``"ERROR: "``.

    Returns:
        List of per-image result dicts, one per successfully processed
        image, each with: ``filename``, ``mask``, ``n_cells``, ``df``
        (per-cell measurements with a ``Source_Image`` column and a
        constant ``Microns_Per_Pixel`` column recording that image's
        own calibration, if any), ``pixel_size_um``, and
        ``display_image`` (the segmentation channel rescaled to uint8,
        kept so a segmentation overlay can be reconstructed later for
        export without re-reading the original file). Images that
        raise an error during processing are skipped (not included in
        the returned list) and reported via ``progress_callback``.
    """
    results = []
    total = len(loaded_images)

    for i, loaded in enumerate(loaded_images, start=1):
        filename = loaded.filename
        try:
            channel_2d = image_io.get_channel(loaded, channel_index)
            seg_result = segmentation.run_segmentation(
                model,
                channel_2d,
                diameter=diameter,
                flow_threshold=flow_threshold,
                cellprob_threshold=cellprob_threshold,
            )

            extra_channel_images = {
                channel_names[idx]: image_io.get_channel(loaded, idx)
                for idx in extra_channel_indices
                if idx < loaded.n_channels
            }

            df = measurements.compute_measurements(
                seg_result.masks,
                intensity_image=channel_2d,
                microns_per_pixel=loaded.pixel_size_um,
                extra_channel_images=extra_channel_images,
            )
            df.insert(0, "Source_Image", filename)
            df["Microns_Per_Pixel"] = loaded.pixel_size_um

            results.append(
                {
                    "filename": filename,
                    "mask": seg_result.masks,
                    "n_cells": seg_result.n_cells,
                    "df": df,
                    "pixel_size_um": loaded.pixel_size_um,
                    "display_image": image_io.to_uint8(channel_2d),
                }
            )
        except Exception as exc:
            if progress_callback:
                progress_callback(i, total, f"ERROR: {filename}: {exc}")
            continue

        if progress_callback:
            progress_callback(i, total, filename)

    return results
