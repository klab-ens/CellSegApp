"""
metadata.py
-----------
Experimental metadata management: a customizable set of fields (e.g.
Experiment, Animal ID, Treatment, ...) filled in per uploaded image --
manually or via CSV upload -- and appended to every cell-level and
image-level result.

Metadata is keyed by image filename throughout this module, so it
naturally persists across reruns and applies uniformly whether one
image (single-image mode) or many (batch mode) are being analyzed.
"""

from __future__ import annotations

import io
from typing import Dict, List, Optional

import pandas as pd

# Default, customizable set of metadata fields. Users can add or
# remove fields at runtime (see ui.render_metadata_field_manager);
# this list is only the starting point.
DEFAULT_METADATA_FIELDS = [
    "Experiment",
    "Animal_ID",
    "Treatment",
    "Genotype",
    "Sex",
    "Tissue",
    "GI_Region",
    "Sample",
    "Field_of_View",
    "Experimental_Group",
]

# Column names that are reserved for identifying rows and must not be
# used as (or collide with) a custom metadata field name.
RESERVED_COLUMN_NAMES = {"Filename", "Source_Image", "Group", "cell_id"}

# Prefix applied to metadata columns when appended to a measurements
# table, so a user-created field name can never collide with the
# "Mean_"/"{marker}_Status"/"Phenotype_" naming conventions used
# elsewhere for column-based feature detection.
METADATA_COLUMN_PREFIX = "Meta_"


def sanitize_field_name(name: str) -> str:
    """Turn a user-typed field name into a safe column-name fragment.

    Strips whitespace at the ends and replaces internal whitespace with
    underscores, e.g. ``"GI region"`` -> ``"GI_region"``.
    """
    return "_".join(str(name).strip().split())


def build_metadata_view(
    filenames: List[str], fields: List[str], records: Dict[str, Dict[str, str]]
) -> pd.DataFrame:
    """Build an editable metadata table for the currently uploaded images.

    Args:
        filenames: Filenames of the currently uploaded images, in
            upload order.
        fields: Current (customizable) metadata field names.
        records: Persisted metadata, ``{filename: {field: value}}``.
            Values for filenames/fields not present default to ``""``.

    Returns:
        DataFrame with columns ``["Filename"] + fields``, one row per
        filename in ``filenames``, in the given order.
    """
    rows = []
    for fname in filenames:
        existing = records.get(fname, {})
        row = {"Filename": fname}
        for field in fields:
            row[field] = existing.get(field, "")
        rows.append(row)
    return pd.DataFrame(rows, columns=["Filename"] + list(fields))


def update_records_from_view(
    records: Dict[str, Dict[str, str]], view_df: pd.DataFrame
) -> Dict[str, Dict[str, str]]:
    """Sync a persisted metadata-records dict from an edited view table.

    Args:
        records: Persisted metadata dict, updated in place.
        view_df: The (possibly hand-edited) table from
            :func:`build_metadata_view`, with a ``Filename`` column.

    Returns:
        The same ``records`` dict (also returned for convenience/chaining).
    """
    for _, row in view_df.iterrows():
        fname = row["Filename"]
        records.setdefault(fname, {})
        for col in view_df.columns:
            if col == "Filename":
                continue
            value = row[col]
            records[fname][col] = "" if pd.isna(value) else str(value)
    return records


def parse_metadata_csv(csv_bytes: bytes, fields: List[str]) -> tuple:
    """Parse an uploaded metadata CSV into per-image records.

    Expects a column identifying each image (``Filename``, ``Image``,
    or ``Source_Image``, matched case-insensitively), plus any subset
    of ``fields`` as additional columns. Extra columns not in
    ``fields`` are ignored (reported as a warning); fields missing from
    the CSV are simply left unfilled for that field.

    Args:
        csv_bytes: Raw CSV file bytes.
        fields: Current metadata field names to look for.

    Returns:
        ``(records, warnings)``: ``records`` is ``{filename: {field:
        value}}`` for every row with a recognized filename, and
        ``warnings`` is a list of human-readable strings describing
        anything that couldn't be matched. ``records`` is ``{}`` (with
        an explanatory warning) if the CSV couldn't be parsed at all or
        had no recognizable filename column.
    """
    warnings: List[str] = []
    try:
        df = pd.read_csv(io.BytesIO(csv_bytes))
    except Exception as exc:
        return {}, [f"Could not parse CSV: {exc}"]

    filename_col = None
    lower_map = {c.lower(): c for c in df.columns}
    for candidate in ("filename", "image", "source_image"):
        if candidate in lower_map:
            filename_col = lower_map[candidate]
            break
    if filename_col is None:
        return {}, [
            "No 'Filename' (or 'Image'/'Source_Image') column found in "
            "the uploaded CSV -- cannot match rows to images."
        ]

    recognized_fields = [f for f in fields if f in df.columns]
    unrecognized = [c for c in df.columns if c != filename_col and c not in fields]
    if unrecognized:
        warnings.append(
            "Ignored CSV columns that don't match a current metadata "
            "field: " + ", ".join(unrecognized)
        )
    missing_fields = [f for f in fields if f not in df.columns]
    if missing_fields:
        warnings.append(
            "CSV has no column for these fields (left unchanged): "
            + ", ".join(missing_fields)
        )

    records: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        fname = str(row[filename_col])
        records[fname] = {
            f: ("" if pd.isna(row[f]) else str(row[f])) for f in recognized_fields
        }

    return records, warnings


def append_metadata_to_df(
    df: pd.DataFrame,
    filename_col: str,
    records: Dict[str, Dict[str, str]],
    fields: List[str],
) -> pd.DataFrame:
    """Append metadata field columns to a cell-level or image-level table.

    Each field is added as a column named ``Meta_{field}`` (e.g.
    ``Meta_Treatment``) -- the prefix keeps user-customizable field
    names from ever colliding with the ``Mean_``/``{marker}_Status``/
    ``Phenotype_`` column-naming conventions used elsewhere for
    feature detection.

    Args:
        df: DataFrame with a column identifying each row's source
            image (e.g. ``Source_Image`` for cell-level data, or
            ``Group`` for an image-level summary table where each row
            is one image, named by filename).
        filename_col: Name of that identifying column in ``df``.
        records: Persisted metadata, ``{filename: {field: value}}``.
        fields: Metadata field names to append, in order.

    Returns:
        A new DataFrame with one ``Meta_{field}`` column per field,
        inserted immediately after ``filename_col``, filled from
        ``records`` (``""`` for any image with no value for a field).
        Returns ``df`` unchanged (a copy) if ``fields`` is empty or
        ``filename_col`` is not present.
    """
    if not fields or filename_col not in df.columns:
        return df.copy()

    result = df.copy()
    meta_columns = [f"{METADATA_COLUMN_PREFIX}{field}" for field in fields]
    for field, meta_col in zip(fields, meta_columns):
        result[meta_col] = result[filename_col].map(
            lambda fname, f=field: records.get(fname, {}).get(f, "")
        )

    # Reorder so the new metadata columns sit right after filename_col.
    other_cols = [c for c in result.columns if c not in meta_columns]
    insert_at = other_cols.index(filename_col) + 1
    new_order = other_cols[:insert_at] + meta_columns + other_cols[insert_at:]
    return result[new_order]
