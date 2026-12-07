"""
Conservative 3D cleanup of ilastik vessel segmentations before Kimimaro.

Expected input
--------------
3D TIFF with:
    label 1 = vessel
    label 2 = background

Processing
----------
1. 3D spherical binary closing, radius 1 voxel.
   Repairs tiny discontinuities and heterogeneous vessel interiors.
2. Fill only small fully enclosed 3D holes.
   Does not fill open spaces or ordinary vascular loops unless they form a
   closed 3D cavity smaller than the configured threshold.
3. Remove small disconnected vessel components.
   This removes isolated ilastik detections while retaining larger vessels.

Outputs per input TIFF
----------------------
*_cleaned.tif
    Same convention as the tracking pipeline: vessel=1, background=2.

*_QC_changes.tif
    0 = unchanged background
    1 = vessel retained
    2 = vessel voxel added by cleanup
    3 = vessel voxel removed by cleanup

*_QC_report.json
    Counts, connected-component statistics, and voxel-change percentages.

The operations are deliberately conservative because false connections are
more damaging than small residual imperfections for vascular skeletonization.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import tifffile
from scipy import ndimage as ndi
from tkinter import Tk, filedialog


# =============================================================================
# CONFIGURATION
# =============================================================================

VESSEL_LABEL = 1
BACKGROUND_LABEL = 2

# Your preprocessed ilastik volumes are approximately 0.9994 um isotropic.
VOXEL_SIZE_UM = 0.9994

# Conservative topology-preserving defaults.
CLOSING_RADIUS_VOXELS = 1
MAX_HOLE_SIZE_VOXELS = 300
MIN_COMPONENT_SIZE_VOXELS = 300

# 26-connectivity in 3D.
CONNECTIVITY = 3

OUTPUT_SUBFOLDER = "cleaned_segmentations"
OVERWRITE = False

# Optional visual QC. Requires napari. Keep False for normal batch work.
OPEN_LAST_RESULT_IN_NAPARI = False


# =============================================================================
# MORPHOLOGY HELPERS
# =============================================================================


def spherical_structure(radius: int) -> np.ndarray:
    """Return a 3D Euclidean ball structuring element."""
    if radius < 0:
        raise ValueError("radius must be >= 0")
    if radius == 0:
        return np.ones((1, 1, 1), dtype=bool)

    z, y, x = np.ogrid[
        -radius : radius + 1,
        -radius : radius + 1,
        -radius : radius + 1,
    ]
    return (z * z + y * y + x * x) <= radius * radius


def count_components(mask: np.ndarray) -> tuple[int, np.ndarray]:
    structure = ndi.generate_binary_structure(3, CONNECTIVITY)
    labels, number = ndi.label(mask, structure=structure)
    sizes = np.bincount(labels.ravel())[1:]
    del labels
    return int(number), sizes


def closing_3d_preserve_borders(mask: np.ndarray, radius: int) -> np.ndarray:
    """3D binary closing with padding so objects touching image borders survive."""
    if radius <= 0:
        return mask.copy()

    pad = radius + 1
    padded = np.pad(mask, pad_width=pad, mode="constant", constant_values=False)
    closed = ndi.binary_closing(
        padded,
        structure=spherical_structure(radius),
        iterations=1,
        border_value=0,
    )
    crop = (slice(pad, -pad), slice(pad, -pad), slice(pad, -pad))
    return closed[crop]


def fill_small_enclosed_holes(mask: np.ndarray, max_hole_size: int) -> tuple[np.ndarray, int, int]:
    """Fill only fully enclosed 3D background cavities up to max_hole_size."""
    if max_hole_size <= 0:
        return mask.copy(), 0, 0

    # binary_fill_holes marks every fully enclosed cavity. We then retain only
    # cavities below the configured size threshold.
    all_filled = ndi.binary_fill_holes(mask)
    hole_mask = all_filled & ~mask
    del all_filled

    if not np.any(hole_mask):
        return mask.copy(), 0, 0

    structure = ndi.generate_binary_structure(3, CONNECTIVITY)
    labels, number = ndi.label(hole_mask, structure=structure)
    sizes = np.bincount(labels.ravel())

    eligible = np.zeros(len(sizes), dtype=bool)
    if len(sizes) > 1:
        eligible[1:] = sizes[1:] <= max_hole_size

    fill_mask = eligible[labels]
    filled = mask | fill_mask

    filled_voxels = int(fill_mask.sum())
    filled_holes = int(np.count_nonzero(eligible[1:])) if number else 0

    del labels, hole_mask, fill_mask, eligible
    return filled, filled_voxels, filled_holes


def remove_small_components(mask: np.ndarray, min_size: int) -> tuple[np.ndarray, int, int]:
    """Remove 3D vessel components smaller than min_size voxels."""
    if min_size <= 1:
        return mask.copy(), 0, 0

    structure = ndi.generate_binary_structure(3, CONNECTIVITY)
    labels, number = ndi.label(mask, structure=structure)
    sizes = np.bincount(labels.ravel())

    keep = np.ones(len(sizes), dtype=bool)
    keep[0] = False
    if len(sizes) > 1:
        keep[1:] = sizes[1:] >= min_size

    cleaned = keep[labels]
    removed_mask = mask & ~cleaned
    removed_voxels = int(removed_mask.sum())
    removed_components = int(
        np.sum((sizes[1:] > 0) & (sizes[1:] < min_size))
    ) if number else 0

    del labels, keep, removed_mask
    return cleaned, removed_voxels, removed_components


# =============================================================================
# IO AND CLEANUP
# =============================================================================


def load_vessel_mask(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = tifffile.imread(path)
    if raw.ndim != 3:
        raise RuntimeError(f"Expected 3D TIFF, got shape {raw.shape}: {path}")

    unique = np.unique(raw)
    if VESSEL_LABEL not in unique:
        raise RuntimeError(
            f"Vessel label {VESSEL_LABEL} not found. Labels present: {unique.tolist()}"
        )

    unexpected = [int(v) for v in unique if int(v) not in (VESSEL_LABEL, BACKGROUND_LABEL)]
    if unexpected:
        print(f"WARNING: unexpected labels {unexpected}; only label {VESSEL_LABEL} is treated as vessel.")

    return raw, raw == VESSEL_LABEL


def write_imagej_tiff(path: Path, array: np.ndarray) -> None:
    tifffile.imwrite(
        path,
        array,
        imagej=True,
        resolution=(1.0 / VOXEL_SIZE_UM, 1.0 / VOXEL_SIZE_UM),
        metadata={
            "axes": "ZYX",
            "spacing": float(VOXEL_SIZE_UM),
            "unit": "um",
        },
    )


def process_file(path: Path) -> dict:
    output_dir = path.parent / OUTPUT_SUBFOLDER
    output_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = output_dir / f"{path.stem}_cleaned.tif"
    qc_path = output_dir / f"{path.stem}_QC_changes.tif"
    report_path = output_dir / f"{path.stem}_QC_report.json"

    if cleaned_path.exists() and not OVERWRITE:
        print(f"SKIP, output exists: {cleaned_path.name}")
        return {"status": "skipped", "input": str(path), "cleaned": str(cleaned_path)}

    print("\n" + "=" * 78)
    print(f"INPUT: {path}")

    raw, original = load_vessel_mask(path)
    original_voxels = int(original.sum())
    original_components, original_sizes = count_components(original)

    print(f"Shape Z,Y,X: {original.shape}")
    print(f"Original vessel voxels: {original_voxels:,}")
    print(f"Original connected components: {original_components:,}")

    # Step 1. Close tiny 3D gaps.
    after_closing = closing_3d_preserve_borders(original, CLOSING_RADIUS_VOXELS)
    closing_added = int((after_closing & ~original).sum())
    closing_removed = int((original & ~after_closing).sum())

    # Step 2. Fill only small enclosed 3D cavities.
    after_holes, hole_voxels_filled, holes_filled = fill_small_enclosed_holes(
        after_closing,
        MAX_HOLE_SIZE_VOXELS,
    )
    del after_closing
    gc.collect()

    # Step 3. Remove tiny disconnected vessel detections.
    cleaned, small_voxels_removed, components_removed = remove_small_components(
        after_holes,
        MIN_COMPONENT_SIZE_VOXELS,
    )
    del after_holes
    gc.collect()

    final_voxels = int(cleaned.sum())
    final_components, final_sizes = count_components(cleaned)

    added = cleaned & ~original
    removed = original & ~cleaned
    retained = original & cleaned

    added_voxels = int(added.sum())
    removed_voxels = int(removed.sum())
    net_change = final_voxels - original_voxels
    percent_change = 100.0 * net_change / original_voxels if original_voxels else 0.0

    # Preserve the vessel/background convention expected by the tracking code.
    cleaned_labels = np.where(cleaned, VESSEL_LABEL, BACKGROUND_LABEL).astype(np.uint8)

    # QC label volume.
    # 0 unchanged background, 1 retained vessel, 2 added vessel, 3 removed vessel.
    qc = np.zeros(original.shape, dtype=np.uint8)
    qc[retained] = 1
    qc[added] = 2
    qc[removed] = 3

    write_imagej_tiff(cleaned_path, cleaned_labels)
    write_imagej_tiff(qc_path, qc)

    report = {
        "input": str(path),
        "cleaned_output": str(cleaned_path),
        "qc_changes_output": str(qc_path),
        "shape_zyx": [int(v) for v in original.shape],
        "voxel_size_um": float(VOXEL_SIZE_UM),
        "labels": {
            "vessel": int(VESSEL_LABEL),
            "background": int(BACKGROUND_LABEL),
        },
        "parameters": {
            "closing_radius_voxels": int(CLOSING_RADIUS_VOXELS),
            "maximum_enclosed_hole_size_voxels": int(MAX_HOLE_SIZE_VOXELS),
            "minimum_component_size_voxels": int(MIN_COMPONENT_SIZE_VOXELS),
            "connectivity": int(CONNECTIVITY),
        },
        "before": {
            "vessel_voxels": original_voxels,
            "connected_components": original_components,
            "largest_component_voxels": int(original_sizes.max()) if len(original_sizes) else 0,
            "components_below_300_voxels": int(np.sum(original_sizes < 300)),
        },
        "operations": {
            "closing_added_voxels": closing_added,
            "closing_removed_voxels": closing_removed,
            "small_holes_filled": holes_filled,
            "small_hole_voxels_filled": hole_voxels_filled,
            "small_components_removed": components_removed,
            "small_component_voxels_removed": small_voxels_removed,
        },
        "after": {
            "vessel_voxels": final_voxels,
            "connected_components": final_components,
            "largest_component_voxels": int(final_sizes.max()) if len(final_sizes) else 0,
            "added_vs_original_voxels": added_voxels,
            "removed_vs_original_voxels": removed_voxels,
            "net_voxel_change": int(net_change),
            "net_percent_change": float(percent_change),
        },
        "qc_codes": {
            "0": "unchanged background",
            "1": "retained vessel",
            "2": "added vessel voxel",
            "3": "removed vessel voxel",
        },
    }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Closing added: {closing_added:,} voxels")
    print(f"Small enclosed holes filled: {holes_filled:,} ({hole_voxels_filled:,} voxels)")
    print(f"Small components removed: {components_removed:,} ({small_voxels_removed:,} voxels)")
    print(f"Final connected components: {final_components:,}")
    print(f"Final vessel voxels: {final_voxels:,}")
    print(f"Net vessel-volume change: {percent_change:+.3f}%")
    print(f"Saved cleaned: {cleaned_path}")
    print(f"Saved QC:      {qc_path}")
    print(f"Saved report:  {report_path}")

    del raw, cleaned_labels, qc, retained
    gc.collect()

    return {
        "status": "ok",
        "input": str(path),
        "cleaned": str(cleaned_path),
        "qc": str(qc_path),
        "report": str(report_path),
        "original_mask": original if OPEN_LAST_RESULT_IN_NAPARI else None,
        "cleaned_mask": cleaned if OPEN_LAST_RESULT_IN_NAPARI else None,
        "added_mask": added if OPEN_LAST_RESULT_IN_NAPARI else None,
        "removed_mask": removed if OPEN_LAST_RESULT_IN_NAPARI else None,
    }


def choose_files() -> list[Path]:
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askopenfilenames(
        parent=root,
        title="Select ilastik 3D segmentation TIFFs",
        filetypes=[("TIFF files", "*.tif *.tiff")],
    )
    root.destroy()
    return [Path(p) for p in selected]


def maybe_open_napari(result: dict) -> None:
    if not OPEN_LAST_RESULT_IN_NAPARI or result.get("status") != "ok":
        return

    try:
        import napari
    except ImportError:
        print("Napari is not installed; skipping interactive QC.")
        return

    viewer = napari.Viewer(ndisplay=3)
    viewer.add_labels(result["original_mask"].astype(np.uint8), name="Original vessel mask", opacity=0.25)
    viewer.add_labels(result["cleaned_mask"].astype(np.uint8), name="Cleaned vessel mask", opacity=0.25)
    viewer.add_labels(result["added_mask"].astype(np.uint8), name="Added by cleanup", opacity=0.75)
    viewer.add_labels(result["removed_mask"].astype(np.uint8), name="Removed by cleanup", opacity=0.75)
    napari.run()


# =============================================================================
# MAIN
# =============================================================================


def main(paths: Iterable[str] | None = None) -> None:
    if paths:
        files = [Path(p) for p in paths]
    else:
        files = choose_files()

    if not files:
        print("No files selected.")
        return

    results = []
    errors = []

    for i, path in enumerate(files, start=1):
        print(f"\n[{i}/{len(files)}] {path.name}")
        try:
            results.append(process_file(path))
        except Exception as exc:
            errors.append((path, exc))
            print(f"ERROR: {type(exc).__name__}: {exc}")

    print("\n" + "=" * 78)
    print("BATCH SUMMARY")
    print(f"Selected:  {len(files)}")
    print(f"Processed: {sum(r.get('status') == 'ok' for r in results)}")
    print(f"Skipped:   {sum(r.get('status') == 'skipped' for r in results)}")
    print(f"Errors:    {len(errors)}")

    if errors:
        for path, exc in errors:
            print(f"  {path.name}: {type(exc).__name__}: {exc}")

    if results:
        maybe_open_napari(results[-1])


if __name__ == "__main__":
    main(sys.argv[1:] if len(sys.argv) > 1 else None)
