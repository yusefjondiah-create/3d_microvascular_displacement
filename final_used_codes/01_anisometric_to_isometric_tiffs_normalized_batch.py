"""
anisometric_to_isometric_tiffs_normalized_batch.py
--------------------------------------------------
Batch preprocessing for two-photon vascular TIFF stacks before ilastik.

Pipeline for each TIFF:
    raw selected channel
        -> robust percentile intensity normalization
        -> isotropic resampling
        -> uint8 ImageJ-calibrated TIFF
        -> JSON QC sidecar

Default source voxel size:
    X = 0.3463 um
    Y = 0.3463 um
    Z = 0.9994 um

Default target:
    0.9994 um isotropic

Why normalize before ilastik:
    The same robust percentile rule is applied independently to every volume.
    This reduces global brightness differences caused by acquisition conditions
    while preserving within-volume spatial contrast.

IMPORTANT:
    Use these normalized TIFFs for segmentation / geometry extraction.
    Keep the original raw TIFFs for any quantitative fluorescence-intensity
    analysis. Per-volume normalization intentionally removes absolute intensity
    differences between images.

Dependencies:
    numpy
    tifffile
    scikit-image
"""

# %% CELL 1 -- imports
from pathlib import Path
import gc
import json

import numpy as np
import tifffile
from skimage.transform import resize


# %% CELL 2 -- USER PARAMETERS

# Folder containing the original TIFF files.
INPUT_DIR = Path(
    r"L:\Basic\divh\BMEPH\Ed\YUSEF\Research_Work\04_Method_Window\WindowExData\tiffs\only_tiffs"
)

# File selection.
GLOB_PATTERN = "*.tif"
RECURSIVE = False

# Output folder. A separate folder prevents accidental re-processing of outputs.
OUTPUT_DIR = INPUT_DIR / "normalized_isotropic_pericyte"

# TIFF series and channel.
# -1 means the last series in each TIFF.
SERIES_INDEX = -1
CHANNEL_INDEX = 1

# Physical source voxel size in (Z, Y, X), um.
INPUT_SPACING_ZYX = (0.9994, 0.3463, 0.3463)

# Isotropic output voxel size, um.
TARGET_SPACING_UM = 0.9994

# -------------------------------------------------------------------------
# ROBUST INTENSITY NORMALIZATION
# -------------------------------------------------------------------------
NORMALIZE_INTENSITY = True

# Percentiles are calculated independently for each complete selected volume.
# Values below P_LOW are mapped to 0.
# Values above P_HIGH are mapped to 1.
# Everything between them is scaled linearly.
P_LOW = 0.5
P_HIGH = 99.8

# Output normalization range before uint8 conversion.
NORM_MIN = 0.0
NORM_MAX = 1.0

# -------------------------------------------------------------------------
# RESAMPLING
# -------------------------------------------------------------------------
INTERP_ORDER = 1
ANTI_ALIAS = True

# -------------------------------------------------------------------------
# OUTPUT / QC
# -------------------------------------------------------------------------
OUTPUT_UINT8 = True
SAVE_QC_JSON = True
OVERWRITE = False

# Use tifffile's memmap output when reading a series. This reduces pressure
# on ordinary RAM for large stacks. tifffile may create a temporary memmap
# when the source TIFF itself cannot be mapped directly.
USE_MEMMAP_READ = True


# %% CELL 3 -- helper functions

def list_input_files():
    """Return input TIFF files in deterministic alphabetical order."""
    if RECURSIVE:
        files = sorted(INPUT_DIR.rglob(GLOB_PATTERN))
    else:
        files = sorted(INPUT_DIR.glob(GLOB_PATTERN))

    # Avoid accidental input of files already created in OUTPUT_DIR.
    output_resolved = OUTPUT_DIR.resolve()
    files = [
        p for p in files
        if output_resolved not in p.resolve().parents
    ]
    return files


def inspect_tiff(path):
    """Print all TIFF series for one file."""
    with tifffile.TiffFile(path) as tif:
        print(f"\nFile: {path.name}")
        print(f"Series detected: {len(tif.series)}")
        for i, s in enumerate(tif.series):
            print(
                f"  [{i}] name={s.name!r:>12} "
                f"shape={s.shape} axes={s.axes!r} dtype={s.dtype}"
            )


def to_zcyx(data, axes):
    """
    Reorder an array to canonical (Z, C, Y, X).

    Drops singleton T.
    Adds singleton C if no channel axis exists.
    """
    ax = list(axes)
    arr = data

    if "T" in ax:
        ti = ax.index("T")
        if arr.shape[ti] != 1:
            raise ValueError(
                f"SizeT > 1 is not handled. shape={arr.shape}, axes={axes}"
            )
        arr = np.take(arr, 0, axis=ti)
        ax.pop(ti)

    required = {"Z", "Y", "X"}
    missing = required.difference(ax)
    if missing:
        raise ValueError(
            f"Required spatial axis/axes missing: {sorted(missing)}. "
            f"axes={axes}, shape={arr.shape}"
        )

    if "C" not in ax:
        arr = arr[np.newaxis, ...]
        ax = ["C"] + ax

    order = [ax.index(a) for a in ("Z", "C", "Y", "X")]
    return np.transpose(arr, order)


def robust_percentile_normalize(volume, p_low=P_LOW, p_high=P_HIGH):
    """
    Robust linear per-volume normalization.

    Returns
    -------
    normalized : float32 ndarray
        Values in [NORM_MIN, NORM_MAX].
    stats : dict
        Raw percentile values and clipping fractions for QC.
    """
    if not (0.0 <= p_low < p_high <= 100.0):
        raise ValueError(
            f"Invalid percentiles: P_LOW={p_low}, P_HIGH={p_high}"
        )

    # Percentiles are measured on the original selected channel.
    # For integer TPM data, all voxels are finite.
    if np.issubdtype(volume.dtype, np.floating):
        finite = np.isfinite(volume)
        if not np.any(finite):
            raise ValueError("Selected volume contains no finite voxels.")
        values = volume[finite]
    else:
        values = volume

    lo, hi = np.percentile(values, [p_low, p_high])
    lo = float(lo)
    hi = float(hi)

    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError(
            f"Normalization failed: percentile range is [{lo}, {hi}]."
        )

    # QC is calculated against raw intensities before modification.
    fraction_low = float(np.mean(values <= lo))
    fraction_high = float(np.mean(values >= hi))

    # One float32 copy. Operations below are performed in-place to limit RAM.
    normalized = volume.astype(np.float32, copy=True)

    if np.issubdtype(normalized.dtype, np.floating):
        # Any non-finite source values are placed at the lower bound.
        np.nan_to_num(
            normalized,
            copy=False,
            nan=lo,
            posinf=hi,
            neginf=lo,
        )

    normalized -= lo
    normalized /= (hi - lo)
    np.clip(normalized, 0.0, 1.0, out=normalized)

    if NORM_MIN != 0.0 or NORM_MAX != 1.0:
        normalized *= (NORM_MAX - NORM_MIN)
        normalized += NORM_MIN

    stats = {
        "p_low_percent": float(p_low),
        "p_high_percent": float(p_high),
        "raw_p_low_value": lo,
        "raw_p_high_value": hi,
        "fraction_at_or_below_low": fraction_low,
        "fraction_at_or_above_high": fraction_high,
    }

    return normalized, stats


def calculate_output_shape(shape_zyx):
    """Calculate isotropic output shape from physical voxel sizes."""
    return tuple(
        max(1, int(round(n * s / TARGET_SPACING_UM)))
        for n, s in zip(shape_zyx, INPUT_SPACING_ZYX)
    )


def process_one_file(path):
    """Normalize, isotropically resample, save, and QC one TIFF."""
    print("\n" + "=" * 78)
    print(f"PROCESSING: {path.name}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    spacing_tag = str(TARGET_SPACING_UM).replace(".", "p")
    out_path = (
        OUTPUT_DIR
        / f"{path.stem}_norm_iso{spacing_tag}_c{CHANNEL_INDEX}.tif"
    )
    qc_path = out_path.with_suffix(".json")

    if out_path.exists() and not OVERWRITE:
        print(f"SKIP: output already exists:\n  {out_path}")
        return {
            "status": "skipped",
            "input": str(path),
            "output": str(out_path),
        }

    with tifffile.TiffFile(path) as tif:
        n_series = len(tif.series)

        resolved_series_index = SERIES_INDEX
        if resolved_series_index < 0:
            resolved_series_index = n_series + resolved_series_index

        if not (0 <= resolved_series_index < n_series):
            raise IndexError(
                f"SERIES_INDEX={SERIES_INDEX} is invalid for a file with "
                f"{n_series} series."
            )

        series = tif.series[resolved_series_index]

        print(
            f"Selected series [{resolved_series_index}] "
            f"name={series.name!r}, shape={series.shape}, "
            f"axes={series.axes!r}, dtype={series.dtype}"
        )

        read_out = "memmap" if USE_MEMMAP_READ else None
        raw = series.asarray(out=read_out)
        zcyx = to_zcyx(raw, series.axes)

        n_ch = zcyx.shape[1]
        if not (0 <= CHANNEL_INDEX < n_ch):
            raise ValueError(
                f"CHANNEL_INDEX={CHANNEL_INDEX} is out of range. "
                f"Series contains {n_ch} channel(s)."
            )

        # View only. No additional copy here.
        vol = zcyx[:, CHANNEL_INDEX]
        source_shape = tuple(int(x) for x in vol.shape)
        source_dtype = str(vol.dtype)

        print(
            f"Selected channel {CHANNEL_INDEX}: "
            f"shape(Z,Y,X)={source_shape}, dtype={source_dtype}"
        )

        # -------------------------------------------------------------
        # STEP 1: intensity normalization BEFORE isotropic conversion
        # -------------------------------------------------------------
        if NORMALIZE_INTENSITY:
            vol_work, norm_stats = robust_percentile_normalize(vol)
            print(
                "Normalization: "
                f"P{P_LOW:g}={norm_stats['raw_p_low_value']:.3f}, "
                f"P{P_HIGH:g}={norm_stats['raw_p_high_value']:.3f}"
            )
            print(
                "Clipped voxel fractions: "
                f"low={100.0 * norm_stats['fraction_at_or_below_low']:.3f}%, "
                f"high={100.0 * norm_stats['fraction_at_or_above_high']:.3f}%"
            )
        else:
            vol_work = vol.astype(np.float32, copy=True)
            norm_stats = {
                "enabled": False,
            }

        # The TIFF file stays open until the selected channel has been copied
        # into vol_work. After this point processing no longer depends on it.

    del vol
    del zcyx
    del raw
    gc.collect()

    # -------------------------------------------------------------
    # STEP 2: isotropic resampling
    # -------------------------------------------------------------
    out_shape = calculate_output_shape(source_shape)

    print(
        f"Resampling {source_shape} @ {INPUT_SPACING_ZYX} um "
        f"-> {out_shape} @ {TARGET_SPACING_UM} um isotropic"
    )

    vol_iso = resize(
        vol_work,
        out_shape,
        order=INTERP_ORDER,
        anti_aliasing=ANTI_ALIAS,
        preserve_range=True,
    )

    del vol_work
    gc.collect()

    # -------------------------------------------------------------
    # STEP 3: output conversion
    # -------------------------------------------------------------
    if NORMALIZE_INTENSITY and OUTPUT_UINT8:
        # Normalized range [0, 1] -> [0, 255].
        vol_iso = np.clip(vol_iso, NORM_MIN, NORM_MAX)

        if NORM_MIN != 0.0 or NORM_MAX != 1.0:
            vol_iso = (vol_iso - NORM_MIN) / (NORM_MAX - NORM_MIN)

        vol_out = np.rint(vol_iso * 255.0).astype(np.uint8)
    elif OUTPUT_UINT8:
        # This branch is mainly for debugging with normalization disabled.
        # It intentionally follows the original script's uint8 output logic.
        vol_out = np.clip(np.rint(vol_iso), 0, 255).astype(np.uint8)
    else:
        vol_out = vol_iso.astype(np.float32, copy=False)

    del vol_iso
    gc.collect()

    # -------------------------------------------------------------
    # STEP 4: save ImageJ-calibrated TIFF
    # -------------------------------------------------------------
    tifffile.imwrite(
        out_path,
        vol_out,
        imagej=True,
        resolution=(
            1.0 / TARGET_SPACING_UM,
            1.0 / TARGET_SPACING_UM,
        ),
        metadata={
            "axes": "ZYX",
            "spacing": float(TARGET_SPACING_UM),
            "unit": "um",
        },
    )

    file_size_mb = out_path.stat().st_size / 1e6

    qc = {
        "input_file": str(path),
        "output_file": str(out_path),
        "series_index_requested": int(SERIES_INDEX),
        "series_index_used": int(resolved_series_index),
        "channel_index": int(CHANNEL_INDEX),
        "source_dtype": source_dtype,
        "source_shape_zyx": list(source_shape),
        "source_spacing_zyx_um": list(INPUT_SPACING_ZYX),
        "target_spacing_um": float(TARGET_SPACING_UM),
        "output_shape_zyx": [int(x) for x in vol_out.shape],
        "output_dtype": str(vol_out.dtype),
        "interpolation_order": int(INTERP_ORDER),
        "anti_aliasing": bool(ANTI_ALIAS),
        "normalization_enabled": bool(NORMALIZE_INTENSITY),
        "normalization": norm_stats,
        "output_file_size_mb": float(file_size_mb),
    }

    if SAVE_QC_JSON:
        qc_path.write_text(
            json.dumps(qc, indent=2),
            encoding="utf-8",
        )

    print("DONE")
    print(f"Output shape: {vol_out.shape}")
    print(f"Output dtype: {vol_out.dtype}")
    print(f"File size: {file_size_mb:.1f} MB")
    print(f"Saved: {out_path}")
    if SAVE_QC_JSON:
        print(f"QC:    {qc_path}")

    del vol_out
    gc.collect()

    qc["status"] = "ok"
    return qc


# %% CELL 4 -- inspect files before running

files = list_input_files()

print(f"Input directory: {INPUT_DIR}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Files found: {len(files)}")

if not files:
    raise FileNotFoundError(
        f"No files matched {GLOB_PATTERN!r} in {INPUT_DIR}"
    )

# Inspect the first file so you can confirm series structure before processing.
inspect_tiff(files[0])

print("\nCurrent settings:")
print(f"  SERIES_INDEX       = {SERIES_INDEX}")
print(f"  CHANNEL_INDEX      = {CHANNEL_INDEX}")
print(f"  INPUT_SPACING_ZYX  = {INPUT_SPACING_ZYX} um")
print(f"  TARGET_SPACING_UM  = {TARGET_SPACING_UM} um")
print(f"  NORMALIZATION      = P{P_LOW:g} -> P{P_HIGH:g}")
print(f"  INTERP_ORDER       = {INTERP_ORDER}")
print(f"  ANTI_ALIAS         = {ANTI_ALIAS}")


# %% CELL 5 -- RUN BATCH

results = []
errors = []

for i, path in enumerate(files, start=1):
    print(f"\n[{i}/{len(files)}] {path.name}")

    try:
        result = process_one_file(path)
        results.append(result)
    except Exception as exc:
        error = {
            "input": str(path),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        errors.append(error)
        print(f"ERROR: {type(exc).__name__}: {exc}")

# Batch summary.
print("\n" + "=" * 78)
print("BATCH SUMMARY")
print(f"Files found : {len(files)}")
print(f"Processed   : {sum(r.get('status') == 'ok' for r in results)}")
print(f"Skipped     : {sum(r.get('status') == 'skipped' for r in results)}")
print(f"Errors      : {len(errors)}")
print(f"Output dir  : {OUTPUT_DIR}")

if errors:
    print("\nErrors:")
    for e in errors:
        print(f"  {Path(e['input']).name}: {e['error_type']}: {e['error']}")

# Save one batch-level report.
batch_report = {
    "input_dir": str(INPUT_DIR),
    "output_dir": str(OUTPUT_DIR),
    "glob_pattern": GLOB_PATTERN,
    "recursive": RECURSIVE,
    "files_found": len(files),
    "processed": sum(r.get("status") == "ok" for r in results),
    "skipped": sum(r.get("status") == "skipped" for r in results),
    "errors": errors,
    "settings": {
        "series_index": SERIES_INDEX,
        "channel_index": CHANNEL_INDEX,
        "input_spacing_zyx_um": list(INPUT_SPACING_ZYX),
        "target_spacing_um": TARGET_SPACING_UM,
        "normalization_enabled": NORMALIZE_INTENSITY,
        "p_low": P_LOW,
        "p_high": P_HIGH,
        "interp_order": INTERP_ORDER,
        "anti_alias": ANTI_ALIAS,
        "output_uint8": OUTPUT_UINT8,
    },
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
batch_report_path = OUTPUT_DIR / "batch_preprocessing_report.json"
batch_report_path.write_text(
    json.dumps(batch_report, indent=2),
    encoding="utf-8",
)
print(f"Batch report: {batch_report_path}")
