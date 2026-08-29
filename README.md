# Quantitative Cell Segmentation

A local, modular Streamlit web app for quantitative cell segmentation of
microscopy images, powered by **Cellpose-SAM** (Cellpose v4+).

Upload a microscopy image, pick a channel, segment cells with a single
click, and export the resulting mask, boundary overlay, and per-cell
measurements.

## Features (v1)

- **Standalone desktop mode**: run the app as a native OS window (no
  browser) with `python desktop_launcher.py`, or package it as a
  single distributable executable with PyInstaller. Aside from a
  one-time pretrained-weight download the first time each segmentation
  backend is used, the entire app already runs fully offline. See
  [Desktop app](#desktop-app-standalone-no-browser).
- **VitaminP segmentation backend (optional, single-image mode)**: a
  second segmentation engine alongside Cellpose-SAM, used two ways.
  **H&E histology**: whole-cell segmentation directly from routine
  hematoxylin & eosin brightfield images -- no immunofluorescence
  needed -- with Hematoxylin/Eosin recovered via color deconvolution as
  measurable pseudo-channels, so the existing marker/phenotype pipeline
  still applies. **Multiplex fluorescence (MIF)**: an alternative to
  Cellpose-SAM using a designated nuclear channel plus one or more
  membrane/cytoplasm channels. Requires `pip install vitaminp
  openslide-bin shapely` (pretrained weights download from Hugging Face
  on first use, same as Cellpose-SAM); degrades gracefully with a clear
  message if unavailable. **Not yet supported in batch mode** -- only
  single-image mode currently offers the VitaminP backends.
- **Validation mode**: generates synthetic microscopy images with
  exactly known object count, size, location, and fluorescence
  intensity, runs the application's real measurement pipeline on them,
  and reports quantitative error against that known ground truth for
  cell count, area, centroid, fluorescence intensity, and
  nearest-neighbor distance. This is the app's primary defense against
  silent measurement regressions — treat quantitative results as
  unproven until this passes. The same checks are also available as an
  automated, CI-runnable test suite (`tests/test_validation.py`).
- **Save and reopen an analysis project**: package the uploaded image,
  channel assignments, pixel calibration, segmentation parameters,
  segmentation masks (both the original Cellpose-SAM output and any
  manual corrections), marker thresholds, phenotype definitions, and
  experimental metadata into one portable `.cpseg` file (a plain ZIP —
  no database). Reopening a project resumes exactly where you left
  off, including manual mask corrections, **without re-running
  segmentation**.
- **Comprehensive export system**: download the raw label mask (TIFF),
  segmentation overlay (PNG and TIFF), cell-level measurements,
  image-level summary, phenotype statistics, and spatial measurements
  (all CSV), experimental metadata (CSV), and an **analysis manifest**
  (JSON) recording software/Cellpose versions, the model and every
  segmentation/threshold parameter used, pixel calibration, and the
  analysis date — everything needed to reproduce a result. Batch mode
  provides masks and overlays as multi-page TIFF stacks (one page per
  image) alongside the same set of CSV/JSON exports.
- **Results dashboard**: plot cell count, cell density, mean cell area,
  marker intensity, % marker-positive, phenotype proportions, and
  nearest-neighbor distance — as scatter, box, violin, or histogram
  plots — optionally grouped by any metadata field (e.g. Treatment,
  Genotype, Tissue). Individual biological replicates (one point per
  image) always stay visible, even inside box/violin plots. No
  statistical tests are performed automatically. Export any plot as
  high-resolution PNG, SVG, or PDF.
- **Experimental metadata management**: specify per-image metadata
  (Experiment, Animal/Patient ID, Treatment, Genotype, Sex, Tissue, GI
  Region, Sample, Field of View, Experimental Group) manually in an
  editable table or via CSV upload; fields are fully customizable, and
  metadata is appended to every cell-level and image-level result
- **Batch processing**: upload many images at once, configure
  segmentation and analysis settings **once**, and apply them
  uniformly to every image — with a progress bar while processing.
  Produces three linked output tables: an **individual-cell** table
  (every cell from every image, tagged with its source filename), an
  **image-level summary** (one row per image), and a **combined
  experiment-level** table (one row for the whole batch). Marker
  positivity and phenotypes are computed once on the pooled data (so
  the same threshold applies to every image); spatial nearest-neighbor
  statistics are computed correctly *within* each image and then
  aggregated, since cross-image distances would be meaningless.
- Upload **PNG, JPEG, TIFF, and multi-channel TIFF** images
- Automatic display of the uploaded image
- **Segmentation quality control**: delete, merge, or split objects,
  manually add a missing one, and automatically exclude edge-touching
  or out-of-range-area objects — all measurements recalculate
  automatically, and the original segmentation is always kept so edits
  can be fully reverted
- **Multi-channel fluorescence support**: view any individual channel,
  assign biological marker names (e.g. DAPI, HuC/D, PGP9.5, IBA1,
  CD11B, NOS1), choose which channel to segment, and measure
  fluorescence intensity from any number of other channels within each
  segmented cell
- Channel selector for multi-channel images
- Full segmentation control panel: **model selection**, **channel
  selection**, **GPU vs. CPU**, **cell diameter**, **flow threshold**,
  and **cell probability threshold**, with the current values always
  displayed clearly and a **Reset to defaults** button
- One-click **Cellpose-SAM** segmentation; rerunning with new settings
  updates the mask and overlay in place, no re-upload required
- Side-by-side result view — **original image**, **segmentation
  overlay**, and **label mask** — with a **cell ID toggle** and a
  **mask opacity slider** for the overlay, both updating instantly
  without rerunning segmentation
- Zoom: hover any image and click the expand icon for a fullscreen view
- Total segmented cell count
- Per-cell quantitative measurements in an **interactive, sortable
  table**: cell ID, area, perimeter, equivalent diameter, circularity,
  eccentricity, major/minor axis length, centroid X/Y, and mean/median/
  max fluorescence intensity of the segmentation channel, plus
  **mean/median/max/integrated intensity for every additional channel**
  selected (e.g. `Mean_IBA1`, `Integrated_HuCD`)
- **Marker-positive cell classification**: for every measured channel,
  set an intensity positivity threshold via a live histogram + slider;
  reports positive/negative cell counts and percentage, and stores each
  cell's classification (e.g. `HuCD_Status`) in the results table
- **Multi-marker phenotype classification**: generically combine any
  already-classified markers into named populations (e.g. `IBA1+
  RAMP1+`, `HuCD+ NOS1-`) with no hard-coded marker names; reports cell
  count, percentage of the parent population, mean area, and mean
  fluorescence per phenotype, and stores each cell's membership (e.g.
  `Phenotype_IBA1+RAMP1+`) in the results table
- **Spatial cell-cell analysis**: designate any two classified
  populations as Phenotype A / Phenotype B (e.g. IBA1+ macrophage vs.
  HuCD+ neuron) and compute nearest-neighbor distances between them —
  distance distribution histogram, mean/median distance, and
  count/percentage within any distance thresholds (defaults to 10, 20,
  50, 100 µm) in both directions; per-cell distances are stored in the
  results table and export
- **Spatial calibration**: auto-detects microns-per-pixel from TIFF
  metadata (ImageJ, OME-XML, or standard resolution tags) when
  available, with manual override; adds calibrated (µm) columns
  alongside pixel-based ones, clearly labeled and never altering the
  underlying pixel measurements
- Summary statistics: number of cells, mean/median cell area, and
  mean/median fluorescence intensity
- Export mask (TIFF), measurements (CSV), and overlay image (PNG)

## Project structure

```
cell_seg_app/
├── app.py                # Streamlit entry point / orchestration (single-image + batch + validation modes)
├── desktop_launcher.py    # Optional: runs the app as a standalone desktop window (see "Desktop app")
├── requirements.txt
├── requirements-desktop.txt  # Optional: only needed for desktop_launcher.py
├── README.md
├── tests/
│   └── test_validation.py  # Automated ground-truth validation suite (pytest)
└── src/
    ├── image_io.py        # Upload parsing: PNG/JPEG/TIFF/multi-channel TIFF
    ├── segmentation.py     # Cellpose-SAM model loading + inference
    ├── vitaminp_backend.py   # VitaminP model loading + H&E/MIF inference (optional)
    ├── batch.py             # Multi-image processing loop (reuses segmentation/measurements)
    ├── metadata.py          # Customizable experimental metadata (manual + CSV)
    ├── dashboard.py          # Results-dashboard plotting (scatter/box/violin/histogram)
    ├── project.py            # Save/reopen a .cpseg analysis project (no database)
    ├── validation.py         # Synthetic ground-truth generation + measurement validation
    ├── qc.py                # Mask editing: delete/merge/split/add/exclude
    ├── measurements.py     # Per-cell quantitative measurements (skimage)
    ├── visualization.py    # Colored masks + boundary overlays
    ├── export.py           # TIFF/PNG/CSV/JSON export + analysis manifest
    └── ui.py                # All Streamlit widgets (no processing logic)
```

Each module has a single responsibility, and `app.py` only orchestrates
calls between them — this keeps the codebase easy to extend (e.g.
swapping in a different segmentation model, adding new measurements, or
building a different frontend on top of the same `src/` modules).

## Requirements

- Python 3.10+
- ~3-5 GB free disk space (torch + CUDA runtime libraries, even for
  CPU-only use, are large)
- Internet access on first run, to download pretrained weights for
  whichever segmentation backend(s) you use — Cellpose-SAM (cached in
  `~/.cellpose/models`) and/or VitaminP (cached in `~/.cache/vitaminp`)
- A GPU is optional — the app runs on CPU by default (slower, but no
  GPU required). Enable "Use GPU" in the sidebar if you have a
  CUDA-capable GPU and GPU build of PyTorch.
- VitaminP (optional second segmentation backend, single-image mode
  only) is included in `requirements.txt`; if its install fails or its
  weights can't be downloaded, the app degrades gracefully and
  Cellpose-SAM continues to work normally.

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`)
in your browser.

## Desktop app (standalone, no browser)

Everything in this app already runs entirely on your own machine —
`streamlit run app.py` just happens to use a browser tab as its
display. Two ways to get a more "desktop app" feel, in increasing
order of effort:

### Option 1: native window, one command (recommended)

```bash
pip install -r requirements.txt
pip install -r requirements-desktop.txt
python desktop_launcher.py
```

This starts the same app in the background and opens it in a plain
native OS window instead of a browser tab — no URL bar, no browser
chrome, and it closes cleanly when you close the window. `app.py` and
everything in `src/` are completely unmodified; `desktop_launcher.py`
is a thin, separate wrapper. On Linux, `pywebview` additionally needs
a system GUI toolkit with Python bindings — GTK (`python3-gi`,
`gir1.2-webkit2-4.1`) or Qt (`PyQt6`/`PySide6`) — since Linux has no
built-in system webview; Mac and Windows need nothing extra.

### Option 2: a single distributable executable

To hand someone a double-clickable app that doesn't require them to
install Python or run any commands, package `desktop_launcher.py`
with [PyInstaller](https://pyinstaller.org/). The
[`streamlit-desktop-app`](https://github.com/ohtaman/streamlit-desktop-app)
helper wraps the correct PyInstaller flags for a Streamlit + pywebview
app:

```bash
pip install streamlit-desktop-app
pyinstaller --collect-all streamlit --copy-metadata streamlit \
  --collect-all vitaminp --collect-all cellpose \
  --name "CellSegmentation" --onefile --windowed desktop_launcher.py
```

Realistic expectations for **this specific app**:

- **Build per target OS.** PyInstaller does not cross-compile — build
  on Mac to get a Mac app, on Windows for a `.exe`, etc.
- **The executable will be large** (likely several GB), since it
  bundles Python, PyTorch, and every other dependency. Pretrained
  model weights are *not* included by this command — they still
  download on first use (or bundle them yourself; see below).
- **PyTorch/Cellpose/VitaminP are known to be among the harder
  packages to bundle with PyInstaller** (large binary extensions,
  dynamic imports) and may need additional `--hidden-import` /
  `--collect-all` flags found through trial and error on your target
  platform. This is a genuinely heavier lift than most PyInstaller
  projects — budget time for iteration.
- On Windows, `pywebview` requires the **WebView2 runtime**
  (preinstalled on current Windows 10/11) and .NET Framework 4.0+.

### A note on "without an internet connection"

The app itself makes **no network calls anywhere** except one: the
*first* time you run a segmentation backend, Cellpose-SAM and/or
VitaminP download their pretrained weights (cached afterward in
`~/.cellpose/models` and `~/.cache/vitaminp`). Every other feature —
segmentation once weights are cached, all measurements, calibration,
QC editing, batch processing, the results dashboard, comprehensive
export, project save/reopen, metadata, and validation mode — already
runs fully offline today, in the plain browser-based app, with no
packaging changes needed.

For a genuinely air-gapped machine that will never have internet
access even once, download the weight files on a machine that does
have internet and copy them into the same cache folders (`~/.cellpose/models/`,
`~/.cache/vitaminp/`) on the target machine before first use.

## Usage

### Single image mode

To resume a previous analysis, expand **"Open a saved project
(.cpseg)"** above the uploader, choose a `.cpseg` file, and click
**"Load project"** — this restores the image, masks (including manual
corrections), calibration, thresholds, phenotypes, and metadata
exactly as saved, without re-running segmentation. Otherwise, start
fresh:

1. **Upload** a PNG, JPEG, TIFF, or multi-channel TIFF microscopy image.
2. Under **"Experimental metadata"**, optionally record details for
   this image — Experiment, Animal/Patient ID, Treatment, Genotype,
   Sex, Tissue, GI Region, Sample, Field of View, Experimental Group.
   Type values directly into the table, or upload a CSV (with a
   `Filename` column matching the image) and click **"Apply CSV
   metadata"** to pre-fill it. Use **"Customize metadata fields"** to
   add or remove fields to match your experiment. Metadata is appended
   to every cell in the results table (as `Meta_Experiment`,
   `Meta_Treatment`, etc.) and persists across reruns.
3. If the image has multiple channels, use **"Channel names"** in the
   sidebar to assign a biological marker name to each one (e.g. DAPI,
   HuC/D, PGP9.5, IBA1, CD11B, NOS1). These names are used everywhere
   else in the app -- channel selectors and measurement column names.
4. Use the **"View channel"** selector above the image preview to
   browse any individual channel; this is independent of which channel
   gets segmented.
5. Check the **"Spatial calibration"** section in the sidebar:
   - If the TIFF has pixel-size metadata (ImageJ, OME-XML, or standard
     resolution tags), the detected **microns per pixel** and its
     source are shown automatically and calibration is enabled.
   - If nothing was detected, enter the microns-per-pixel value
     manually (e.g. from your microscope/objective specs) and check
     **"Enable spatial calibration"**.
   - You can always override a detected value by editing the number
     field directly.
6. Adjust **segmentation settings** in the sidebar:
   - *Cellpose model*: choose which pretrained model to run (`cpsam`,
     the Cellpose-SAM foundation model, is recommended and default).
   - *Channel to segment*: shown automatically for multi-channel images
     (e.g. pick a nuclear or membrane marker channel).
   - *Use GPU*: only enabled if a compatible GPU was detected; otherwise
     the app runs on CPU.
   - *Auto-estimate cell diameter*: uncheck to manually set expected
     cell size in pixels.
   - *Flow threshold* / *Cell probability threshold*: tune sensitivity
     if segmentation misses cells or over-segments.
   - A **"Current parameters"** summary below the controls always shows
     exactly what will be used for the next run.
7. In **"Channels to measure"**, pick which other channels to measure
   fluorescence intensity from within each segmented cell (defaults to
   every channel except the one used for segmentation).
8. Click **"Run Cellpose-SAM segmentation"**.
9. Under **"Segmentation quality control"**, fix any segmentation
   errors before measurements are calculated:
   - **Delete** — select object ID(s) and click "Delete selected".
   - **Merge** — select 2+ object IDs (e.g. an object incorrectly
     split into two) and click "Merge selected".
   - **Split** — select one object (e.g. two touching cells merged
     into one blob) and click "Split object"; the "split sensitivity"
     slider controls how aggressively it separates pieces.
   - **Add** — enter a center X/Y and radius for a missed cell and
     click "Add object".
   - **Exclude edge-touching / by area** — remove objects touching the
     image border, or below/above a minimum/maximum area, with one
     click each.
   - Every edit is applied immediately, cell IDs shown in the overlay
     and table update automatically, and **"Revert to original
     segmentation"** restores the untouched Cellpose-SAM output at any
     time — the original is never discarded.
10. Review the three side-by-side panels — **original image**,
   **segmentation overlay** (boundaries + numbered cell IDs), and
   **label mask** — plus the **total cell count**. The parameters used
   to produce the displayed result are shown in an expander above the
   images.
   - Use **"Show cell ID labels"** to toggle numerical IDs on the
     overlay, and the **"Mask overlay opacity"** slider to adjust how
     strongly the colored mask fill is blended in. Both update the
     overlay instantly, without rerunning segmentation.
   - Hover over any image and click the expand icon to zoom in
     fullscreen.
11. Inspect the **per-cell measurements table** and summary statistics
   (always computed from the original, unaltered pixel intensities —
   never from the display or overlay images). When calibration is
   active, calibrated columns (area in µm², perimeter/diameter/axis
   lengths in µm) appear alongside the pixel-based ones, clearly
   labeled with a `_um`/`_um2` suffix so the two are never confused.
   For each additional channel measured, four columns are added named
   after its assigned marker (e.g. `Mean_IBA1`, `Median_IBA1`,
   `Max_IBA1`, `Integrated_IBA1`). Metadata columns (e.g.
   `Meta_Treatment`) appear right after the `Source_Image` column.
12. Under **"Marker-positive classification"**, expand any measured
    channel to set its positivity threshold: a histogram of each cell's
    mean intensity for that channel is shown with the threshold marked,
    and a slider lets you adjust it manually and interactively. The
    number/percentage of positive and negative cells updates instantly,
    and the classification (e.g. `HuCD_Status`: "Positive"/"Negative")
    is added to the measurements table and CSV export for every cell.
13. Under **"Multi-marker phenotype classification"**, build named cell
    populations from any already-classified markers: pick a **parent
    marker + state** (the population percentages are reported against)
    and optionally any number of **additional marker constraints**
    (e.g. picking parent `IBA1+` and adding child `RAMP1+` builds
    "IBA1+ RAMP1+"). Click **"Add phenotype"** to add it to the summary
    table, which reports cell count, percentage of the parent
    population, mean area, and mean fluorescence per channel for every
    defined phenotype. Each cell's membership (e.g.
    `Phenotype_IBA1+RAMP1+`: "Yes"/"No") is added to the measurements
    table and CSV export. Use **"Remove"** to delete a phenotype.
14. Under **"Spatial cell-cell analysis"**, designate **Phenotype A**
    and **Phenotype B** from any classified marker or defined phenotype
    (e.g. Phenotype A = `IBA1+` macrophage, Phenotype B = `HuCD+`
    neuron), optionally editing the distance thresholds (defaults to
    10, 20, 50, 100 — in µm if spatial calibration is active, otherwise
    pixels). Click **"Add spatial analysis"** to see, for each cell in
    Phenotype A, its distance to the nearest Phenotype B cell (and vice
    versa): a distance-distribution histogram, mean/median
    nearest-neighbor distance, and a table of how many/what percentage
    of each population fall within each threshold of the other. Each
    cell's nearest-neighbor distance (e.g. `Dist_IBA1+_to_HuCD+_um`) is
    added to the measurements table and CSV export.
15. Under **"Comprehensive export"**, download any of: the **mask**
    (TIFF), the **overlay** (PNG or TIFF), **cell-level measurements**
    (CSV — including pixel-based, calibrated, metadata,
    marker-classification, phenotype, and spatial-distance columns),
    the **image-level summary** (CSV), **phenotype statistics** (CSV,
    once a phenotype is defined), **spatial measurements** (CSV, once a
    spatial analysis is defined), **experimental metadata** (CSV), the
    **analysis manifest** (JSON) — a complete reproducibility record of
    the software/Cellpose versions, model, every segmentation and
    threshold parameter, pixel calibration, and the date of analysis —
    and **Save project (.cpseg)**, a single portable file bundling
    everything above (image, masks, corrections, thresholds,
    phenotypes, metadata) so you can reopen this exact analysis later.
16. Under **"Results dashboard"**, pick a **metric** (cell count,
    density, mean area, marker intensity, % marker-positive, phenotype
    proportion, or nearest-neighbor distance), optionally **group by**
    a metadata field, and choose a **plot type** (Scatter, Box, Violin,
    or Histogram). With a single image there's only one data point, so
    the dashboard becomes genuinely useful once you have several images
    to compare (see batch mode below). Download the plot as
    high-resolution **PNG, SVG, or PDF**. No statistical tests are run.
17. Change any setting and click **"Run Cellpose-SAM segmentation"**
    again — the mask and overlay update immediately without needing to
    re-upload the image. Use **"Reset to defaults"** at any time to
    restore all segmentation settings to their initial values.

#### Using VitaminP instead of Cellpose-SAM

After uploading an image (step 1 above), the **"Segmentation
backend"** selector in the sidebar offers two VitaminP options instead
of Cellpose-SAM. Requires `pip install vitaminp openslide-bin shapely`
(see [Requirements](#requirements)); if unavailable, selecting either
option shows a clear message and upload/preview still work.

- **VitaminP — H&E histology**: for a routine hematoxylin & eosin
  brightfield image (a standard 3-channel RGB upload). No channel
  selection is needed — the full image is segmented directly. Choose a
  **model** (`flex` is general-purpose; `syn` is trained specifically
  for H&E-only input), whether to segment **nuclei only** or **whole
  cell**, a detection threshold, and a minimum cell area in µm². After
  running, the measurements table uses **Hematoxylin** (nuclei stain)
  as the base intensity and **Eosin** (cytoplasm/ECM stain) as an
  additional measured channel — recovered via color deconvolution — so
  marker-positivity thresholds, phenotypes, and spatial analysis all
  work exactly as they do for fluorescence data.
- **VitaminP — Multiplex fluorescence (MIF)**: an alternative to
  Cellpose-SAM for multi-channel fluorescence images. Assign channel
  names as usual, then designate one **nuclear channel** (e.g. DAPI)
  and one or more **membrane/cytoplasm channel(s)** — VitaminP uses
  both together to find whole-cell boundaries. Which channels to
  *measure* fluorescence from afterward is a separate, independent
  choice, exactly as with Cellpose-SAM.

Both VitaminP backends produce a normal label mask, so quality-control
editing, calibration, measurements, thresholds, phenotypes, spatial
analysis, the results dashboard, comprehensive export, and save/reopen
project all work identically regardless of which backend produced the
mask. **VitaminP is not yet available in batch mode** — only
single-image mode currently offers it.

### Batch processing mode

1. Switch **"Processing mode"** to **"Batch processing"** in the sidebar.
2. **Upload multiple images** at once (same supported formats).
   Images are assumed to share a consistent channel layout; the app
   warns if uploaded images have different channel counts.
3. Under **"Experimental metadata"**, fill in metadata for the whole
   batch at once: the editable table shows one row per uploaded image.
   For many images, upload a CSV (one row per image, with a `Filename`
   column matching each upload) and click **"Apply CSV metadata"** to
   bulk-fill the table, then hand-edit any remaining cells directly.
   The same customizable fields and CSV format work in both modes.
4. Configure settings **once**, applied to every image in the batch:
   channel names, a spatial-calibration strategy (auto-detect each
   image's own TIFF metadata, or one manual µm/pixel value for all),
   segmentation settings (model, diameter, flow/cell-probability
   thresholds, GPU), and which channels to measure fluorescence from.
5. Click **"Run Cellpose-SAM segmentation"** — a progress bar and
   status line track processing across all images; any image that
   fails is skipped with an error message, without stopping the batch.
6. Set marker-positivity thresholds and define phenotypes exactly as
   in single-image mode, except the histogram, slider, and resulting
   classification are computed on the **pooled cells from every
   image at once** — so one threshold/phenotype definition applies
   identically across the whole batch.
7. Define spatial analyses (Phenotype A vs. Phenotype B) once; nearest-
   neighbor distances are computed correctly **within each image**
   (never compared across images) and then aggregated for display and
   for the summary tables.
8. Review the three linked output tables:
   - **Individual-cell results** — every cell from every image, with a
     `Source_Image` column and each image's metadata (e.g.
     `Meta_Treatment`) appended.
   - **Image-level summary** — one row per image: cell count, mean
     area/intensity, marker-positivity and phenotype percentages,
     mean/median nearest-neighbor distance, and that image's metadata.
   - **Combined experiment-level** — a single row aggregating every
     cell from every image in the batch (metadata is per-image and so
     isn't included in this combined row).
9. Under **"Comprehensive export"**, download: the **masks** and
   **overlays** as multi-page TIFF stacks (one page per image, in
   upload order — PNG overlay export is single-image-mode only),
   **individual-cell**, **image-level**, **phenotype statistics**
   (once defined), **spatial measurements** (once defined),
   **combined experiment-level**, and **experimental metadata** as
   CSVs, and the **analysis manifest** (JSON) — recording software and
   Cellpose versions, the model and every parameter/threshold used
   across the whole batch, the calibration strategy, and the date, for
   full reproducibility.
10. Under **"Results dashboard"**, plot any metric across all your
    images — Scatter, Box, Violin, or Histogram — grouped by any
    metadata field (e.g. compare **cell density** or **% IBA1+ positive**
    across Treatment groups). Every image is always shown as an
    individual point, even on box/violin plots, so replicate spread is
    never hidden behind a summary statistic. Download the plot as
    high-resolution PNG, SVG, or PDF. No statistical tests are run
    automatically.

### Validation mode

This app is scientific measurement software, not a demo — treat its
quantitative output as unproven until validation passes. Switch
**"Processing mode"** to **"Validation"** to check this at any time:

1. Configure the synthetic test: number of cells, image size, random
   seed, optional pixel noise (0 = exact/noise-free check; a positive
   value adds realistic Gaussian noise, validated with a
   statistically-derived tolerance instead of an exact match), and
   optional spatial calibration.
2. Click **"Run validation"**. The app generates a synthetic
   microscopy image with *exactly known* cell count, size, location,
   and fluorescence intensity (cells are placed so they never touch or
   overlap, keeping the known count unambiguous), runs its own real
   measurement pipeline against that known ground truth, and reports
   the result.
3. Review the **overall PASS/FAIL banner**, the synthetic image with
   its ground-truth mask overlaid (a visual sanity check), and two
   comparison tables — **measurement pipeline** (cell count, area,
   centroid, fluorescence intensity, including any extra channels) and
   **spatial measurements** (nearest-neighbor distance, checked against
   an independently computed reference) — each showing ground truth vs.
   measured value, mean/max absolute error, tolerance, and a per-metric
   pass/fail.
4. If Cellpose-SAM's and/or VitaminP's pretrained weights are
   reachable, matching **full pipeline** checks also run real
   segmentation on the synthetic image and compare the *detected* cell
   count to the known count for each backend — each is skipped (not
   failed) with a clear reason when its weights can't be downloaded,
   since that's an environment limitation, not a measurement error.
   (VitaminP's H&E mode isn't covered here — it needs a realistic
   brightfield histology image, not a synthetic fluorescence blob
   image, so validating it would need a different synthetic-image
   generator than this mode provides.)

The same checks run as an automated test suite:

```bash
pip install -r requirements.txt   # includes pytest
pytest tests/test_validation.py -v
```

This suite is the project's primary defense against silent measurement
regressions (e.g. a wrong calibration exponent, an accidentally
normalized intensity image, or a channel mix-up) — the kind of bug
that produces plausible-looking but scientifically wrong numbers
without ever raising an exception. Several tests deliberately inject a
known error and assert that validation correctly fails, so the suite's
ability to catch real problems is itself verified, not assumed.

## Notes on Cellpose-SAM

- The first time you run segmentation, Cellpose downloads the `cpsam`
  pretrained model weights from Hugging Face. This requires outbound
  internet access; if it's unavailable, the app will show a clear error
  message rather than crashing (uploading/previewing images still
  works without it).
- Model loading is cached (`st.cache_resource`) so it only happens once
  per app session, not on every rerun.

## Notes on VitaminP

- VitaminP ([idso-fa1-pathology/VitaminP](https://github.com/idso-fa1-pathology/VitaminP))
  is a vision-transformer model for whole-cell segmentation, published
  April 2026. Its code (the `vitaminp` PyPI package) is MIT licensed;
  the associated research preprint is separately CC BY-NC-SA
  licensed — that only affects reuse of the paper's text/figures, not
  the software.
- Like Cellpose-SAM, pretrained weights download from Hugging Face Hub
  on first use (cached in `~/.cache/vitaminp`) and require outbound
  internet access; unavailability is handled the same way (a clear
  message, not a crash).
- VitaminP's own inference API is oriented around whole-slide images
  (tiled, disk-file-based processing). This app writes the current
  image to a temporary file, runs VitaminP on it, converts the
  returned cell contours into the same label-mask format Cellpose-SAM
  produces, and cleans up the temporary file — everything downstream
  (measurements, QC, export, etc.) is identical either way.
- Only single-image mode currently supports VitaminP; batch mode
  remains Cellpose-SAM only.

## Extending this app

- **New measurements**: add properties to `_BASE_PROPERTIES` /
  `_INTENSITY_PROPERTIES` in `src/measurements.py` (any
  `skimage.measure.regionprops_table`-supported property works).
- **3D / Z-stacks**: `image_io.py` currently max-projects 4D TIFFs
  (e.g. `C, Z, Y, X`) down to 2D per channel; a future version could
  add a Z-slice selector and 3D Cellpose segmentation.
- **Batch processing**: wrap `segmentation.run_segmentation` and
  `measurements.compute_measurements` in a loop over multiple uploaded
  files.
- **Alternative frontends**: since `src/` contains no Streamlit-only
  logic outside of `ui.py`, the other modules can be reused directly
  in a CLI script, Jupyter notebook, or different web framework.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| "Cellpose-SAM is not available" warning | `torch`/`cellpose` not installed, or installation failed. Re-run `pip install -r requirements.txt`. |
| Segmentation fails with a download/network error | The `cpsam` weights couldn't be fetched from Hugging Face. Check internet access / firewall rules for `huggingface.co`. |
| Very slow segmentation | Running on CPU. Enable GPU in the sidebar if you have a CUDA GPU + GPU build of torch installed. |
| Out of disk space during `pip install` | `torch` + its CUDA runtime dependencies require several GB even for CPU-only use; ensure enough free disk space before installing. |
