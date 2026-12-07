#!/usr/bin/env python3
"""Simple Ed-style validation of distance-field registration against ground truth.

PURPOSE
=======
This script answers one question:

    Did the registration recover the known synthetic baseline-to-target motion?

It follows the validation logic used with Ed:

1. Evaluate the estimated and ground-truth displacement in the baseline grid.
2. Compare physical X, Y, and Z components separately.
3. Compare displacement magnitude and vector endpoint error.
4. Recalculate BOTH Jacobians from the two displacement fields on the same grid.
5. Report error mean, error SD, RMSE, Pearson r, and Lin's CCC.

WHY THIS SCRIPT DOES NOT USE THE ORDINARY DISPLACEMENT FILES
======================================================-======
Version-2 registration outputs separate motion into:

* ``rigid_displacement_*.tif``: global repositioning.
* ``displacement_*.tif``: residual non-rigid tissue deformation.
* ``combined_displacement_*.tif``: the full transform used for registration.

The synthetic ground truth describes the full baseline-to-target transform.
Therefore this validation uses ``combined_displacement_*.tif``. Comparing the
residual field with full ground truth is not a valid like-for-like test.

WHY THE JACOBIAN IS RECALCULATED
================================
``jacobian_determinant.tif`` in version 2 belongs to the residual non-rigid
field. It must not be compared with a full-transform ground-truth Jacobian.
This script calculates:

    F = I + gradient(u)
    J = determinant(F)

for both the combined estimated field and the resampled GT field, with the same
grid spacing, axis order, and finite-difference implementation. The supplied GT
Jacobian and saved residual Jacobian are used only for consistency diagnostics.

COORDINATE CONVENTION
=====================
The default ``ed`` convention reproduces the previously resolved synthetic-GT
mapping:

* GT spatial flips: X=True, Y=False, Z=True
* GT vector signs: X=-1, Y=+1, Z=-1
* Estimated arrays: Z,Y,X
* Vector components: physical X,Y,Z in micrometres
* Field direction: baseline coordinate -> corresponding target coordinate

Use ``--convention identity`` only when GT and estimated fields already share
the same spatial orientation and component signs.

RUNNING THE SCRIPT
==================
With file dialogs:

    python simple_Ed_ground_truth_validation.py

From the command line:

    python simple_Ed_ground_truth_validation.py \
        REGISTRATION_RESULTS_FOLDER \
        GT_DISPLACEMENT.nii.gz \
        GT_MAGNITUDE.nii.gz \
        GT_JACOBIAN.nii.gz

The magnitude and Jacobian NIfTI files are consistency checks. Primary
magnitude and Jacobian validation is derived from the GT vector field.

DEPENDENCIES
============
    python -m pip install numpy scipy matplotlib nibabel tifffile

FIGURES
=======
Edit FIGURE_STYLE below to change canvas sizes, colors, fonts, color maps,
point density, and output formats. Figures are saved as PNG and PDF by default.
All image panels use physical micrometre coordinates. If saved masks are on the
input grid while the displacement field uses grid 2 or 4 (or vice versa), masks
are sampled onto the displacement-field grid using physical voxel spacing.
Additional plots show signed X/Y/Z errors against baseline position, four
error histograms, and a descriptive Bland-Altman plot for vector magnitude.
These three figures default to GT magnitude >= 0.5 µm, independently of the
validation report's --moving-threshold-um setting.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import nibabel as nib
    import numpy as np
    import tifffile
    from scipy.ndimage import affine_transform, map_coordinates
    from scipy.stats import pearsonr
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install with:\n"
        "  python -m pip install numpy scipy matplotlib nibabel tifffile\n"
        f"Original error: {exc}"
    ) from exc


SCRIPT_VERSION = "1.2.0"
EPS = 1e-12
RANDOM_SEED = 20260920

# Publication figure controls. Change these values and rerun to restyle figures.
FIGURE_STYLE = {
    "formats": ("png", "pdf"),  # e.g. ("png", "svg")
    "dpi": 300,
    "font_family": "DejaVu Sans",
    "font_size": 14,
    "title_size": 16,
    "main_size_inches": (14, 12),
    "parity_size_inches": (14, 8.5),
    "diagnostic_size_inches": (14, 8.5),
    "position_size_inches": (13, 10),
    "histogram_size_inches": (10, 7.5),
    "bland_altman_size_inches": (7.5, 6),
    "canvas": "#FFFFFF",
    "ink": "#17232B",
    "quiet_ink": "#52616B",
    "baseline_only": "#1AA68A",
    "target_only": "#E252A4",
    "overlap": "#F3F5F6",
    "mask_background": "#16242D",
    "magnitude_cmap": "magma",
    "endpoint_cmap": "inferno",
    "jacobian_cmap": "RdBu_r",
    "parity_point_color": "#286995",
    "parity_point_size": 8,  # scatter marker area in points squared
    "parity_point_alpha": 0.22,
    "parity_point_marker": "o",
    "position_point_size": 5,
    "position_point_alpha": 0.28,
    "histogram_bins": 60,
    "histogram_color": "#438DBA",
    "histogram_edge_color": "#274A60",
    "bias_line_color": "#A84432",
    "agreement_line_color": "#77569B",
    "parity_min_span_um": 0.10,
    "parity_min_span_jacobian": 0.10,
    "identity_color": "#34424C",
    "annotation_background": "#F2F6F8",
}


@dataclass(frozen=True)
class Convention:
    name: str
    spatial_flips_xyz: tuple[bool, bool, bool]
    component_signs_xyz: tuple[float, float, float]


CONVENTIONS = {
    "ed": Convention("ed", (True, False, True), (-1.0, 1.0, -1.0)),
    "identity": Convention("identity", (False, False, False), (1.0, 1.0, 1.0)),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simple full-transform validation against synthetic ground truth."
    )
    parser.add_argument("results_dir", nargs="?", type=Path)
    parser.add_argument("gt_displacement", nargs="?", type=Path)
    parser.add_argument("gt_magnitude", nargs="?", type=Path)
    parser.add_argument("gt_jacobian", nargs="?", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--convention",
        choices=tuple(CONVENTIONS),
        default="ed",
        help="GT coordinate convention. Default: ed",
    )
    parser.add_argument(
        "--moving-threshold-um",
        type=float,
        default=0.5,
        help="GT magnitude threshold separating moving and stationary regions. Default: 0.25",
    )
    parser.add_argument(
        "--figure-motion-threshold-um",
        type=float,
        default=0.5,
        help="GT magnitude cutoff for position, histogram, and Bland-Altman figures. Default: 0.5 µm",
    )
    parser.add_argument(
        "--gt-vector-axis",
        default="auto",
        help="Axis containing the three GT vector components. Default: auto",
    )
    parser.add_argument(
        "--max-plot-points",
        type=int,
        default=20000,
        help="Maximum deterministic scatter sample per panel; 0 plots all voxels. Default: 50000",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.moving_threshold_um < 0:
        parser.error("--moving-threshold-um must be non-negative")
    if args.figure_motion_threshold_um < 0:
        parser.error("--figure-motion-threshold-um must be non-negative")
    if args.max_plot_points < 0:
        parser.error("--max-plot-points must be non-negative (0 means all points)")
    return args


def select_paths(args: argparse.Namespace) -> argparse.Namespace:
    required = (
        args.results_dir,
        args.gt_displacement,
        args.gt_magnitude,
        args.gt_jacobian,
    )
    if all(value is not None for value in required):
        if args.output_dir is None:
            args.output_dir = args.results_dir / "simple_Ed_GT_validation"
        return args

    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise SystemExit("Supply the four input paths on the command line.") from exc

    root = tk.Tk()
    root.withdraw()
    if args.results_dir is None:
        value = filedialog.askdirectory(title="1 of 4: Select registration RESULTS folder")
        args.results_dir = Path(value) if value else None
    file_types = [("NIfTI", "*.nii *.nii.gz"), ("All files", "*.*")]
    if args.gt_displacement is None:
        value = filedialog.askopenfilename(
            title="2 of 4: Select GT DISPLACEMENT NIfTI", filetypes=file_types
        )
        args.gt_displacement = Path(value) if value else None
    if args.gt_magnitude is None:
        value = filedialog.askopenfilename(
            title="3 of 4: Select GT MAGNITUDE NIfTI", filetypes=file_types
        )
        args.gt_magnitude = Path(value) if value else None
    if args.gt_jacobian is None:
        value = filedialog.askopenfilename(
            title="4 of 4: Select GT JACOBIAN NIfTI", filetypes=file_types
        )
        args.gt_jacobian = Path(value) if value else None
    root.destroy()

    if any(
        value is None
        for value in (
            args.results_dir,
            args.gt_displacement,
            args.gt_magnitude,
            args.gt_jacobian,
        )
    ):
        raise SystemExit("File selection was cancelled.")
    if args.output_dir is None:
        args.output_dir = args.results_dir / "simple_Ed_GT_validation"
    return args


def read_tiff(path: Path, dtype=np.float32) -> np.ndarray:
    array = np.squeeze(np.asarray(tifffile.imread(path), dtype=dtype))
    if array.ndim != 3:
        raise ValueError(f"{path.name}: expected a 3-D TIFF, found {array.shape}")
    return array


def write_tiff(path: Path, array: np.ndarray) -> None:
    tifffile.imwrite(
        path,
        np.asarray(array, dtype=np.float32),
        photometric="minisblack",
        metadata={"axes": "ZYX"},
    )


def require_file(folder: Path, name: str) -> Path:
    path = folder / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing registration output: {path}")
    return path


def load_estimated_full_field(results_dir: Path, summary: dict) -> tuple[dict, str]:
    """Load the full transform used for the final registered target mask."""
    combined_names = {
        "dx": "combined_displacement_dx_um.tif",
        "dy": "combined_displacement_dy_um.tif",
        "dz": "combined_displacement_dz_um.tif",
    }
    combined_available = all((results_dir / name).is_file() for name in combined_names.values())

    version = int(summary.get("output_convention_version", 1))
    primary = str(summary.get("primary_displacement_component", ""))
    if version >= 2 and primary == "residual_nonrigid_after_rigid_correction":
        if not combined_available:
            raise FileNotFoundError(
                "This is a version-2 result, but combined displacement TIFFs are missing. "
                "The ordinary displacement TIFFs are residual non-rigid motion and must not "
                "be compared with full synthetic ground truth."
            )
        names = combined_names
        source = "combined rigid + non-rigid field"
    elif combined_available:
        names = combined_names
        source = "combined rigid + non-rigid field"
    else:
        names = {
            "dx": "displacement_dx_um.tif",
            "dy": "displacement_dy_um.tif",
            "dz": "displacement_dz_um.tif",
        }
        source = "legacy full displacement field"

    field = {name: read_tiff(require_file(results_dir, filename)) for name, filename in names.items()}
    shape = field["dx"].shape
    if any(array.shape != shape for array in field.values()):
        raise ValueError("Estimated displacement component shapes differ")
    field["magnitude"] = np.sqrt(
        field["dx"] ** 2 + field["dy"] ** 2 + field["dz"] ** 2
    ).astype(np.float32)
    return field, source


def detect_vector_axis(shape: tuple[int, ...], requested: str) -> int:
    if requested != "auto":
        axis = int(requested)
        if axis < 0:
            axis += len(shape)
        if not 0 <= axis < len(shape) or shape[axis] != 3:
            raise ValueError(f"Vector axis {requested} is invalid for GT shape {shape}")
        return axis
    candidates = [axis for axis, length in enumerate(shape) if length == 3]
    if shape[-1] == 3:
        return len(shape) - 1
    if shape[0] == 3:
        return 0
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        f"Cannot determine the GT vector axis from shape {shape}. "
        "Set --gt-vector-axis explicitly."
    )


def load_gt_vector(path: Path, vector_axis: str) -> tuple[np.ndarray, dict]:
    image = nib.load(str(path))
    data = np.asarray(image.dataobj, dtype=np.float32)
    while data.ndim > 4 and 1 in data.shape:
        data = np.squeeze(data)
    if data.ndim != 4:
        raise ValueError(f"{path.name}: expected a 4-D vector NIfTI, found {data.shape}")
    axis = detect_vector_axis(data.shape, vector_axis)
    data = np.moveaxis(data, axis, -1)
    if data.shape[-1] != 3:
        raise ValueError(f"{path.name}: vector axis does not contain three components")
    return data, {
        "path": str(path.resolve()),
        "original_shape": list(image.shape),
        "vector_axis": int(axis),
        "affine": np.asarray(image.affine).tolist(),
        "zooms": [float(value) for value in image.header.get_zooms()],
    }


def load_gt_scalar(path: Path) -> tuple[np.ndarray, dict]:
    image = nib.load(str(path))
    data = np.squeeze(np.asarray(image.dataobj, dtype=np.float32))
    if data.ndim != 3:
        raise ValueError(f"{path.name}: expected a 3-D scalar NIfTI, found {data.shape}")
    return data, {
        "path": str(path.resolve()),
        "original_shape": list(image.shape),
        "affine": np.asarray(image.affine).tolist(),
        "zooms": [float(value) for value in image.header.get_zooms()],
    }


def validated_spacing(summary: dict, key: str) -> np.ndarray:
    spacing = np.asarray(summary.get(key, []), dtype=float)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError(f"summary.json lacks valid {key}: {spacing}")
    return spacing


def field_spacing_xyz(summary: dict, shape_zyx: tuple[int, int, int]) -> np.ndarray:
    """Use the actual displacement TIFF grid, which can be input or coarse grid."""
    input_shape = tuple(summary.get("input_shape_zyx", ()))
    input_spacing_xyz = validated_spacing(summary, "input_spacing_zyx_um")[::-1]
    registration_spacing_xyz = validated_spacing(summary, "registration_grid_spacing_xyz_um")
    if shape_zyx == input_shape:
        spacing_xyz = input_spacing_xyz
    else:
        spacing_xyz = registration_spacing_xyz
    if input_shape and len(input_shape) == 3:
        input_extent = (np.asarray(input_shape, dtype=float) - 1) * input_spacing_xyz[::-1]
        field_extent = (np.asarray(shape_zyx, dtype=float) - 1) * spacing_xyz[::-1]
        tolerance = np.maximum(input_spacing_xyz[::-1], spacing_xyz[::-1]) * 1.05
        if np.any(np.abs(input_extent - field_extent) > tolerance):
            raise ValueError(
                f"Estimated field {shape_zyx} at {spacing_xyz} µm does not cover the "
                f"input {input_shape} at {input_spacing_xyz} µm. Check summary.json."
            )
    return spacing_xyz


def registration_grid(summary: dict, shape_zyx: tuple[int, int, int]) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Return physical XYZ coordinates at estimated-field sample locations."""
    spacing_xyz = field_spacing_xyz(summary, shape_zyx)
    nz, ny, nx = shape_zyx
    x = np.arange(nx, dtype=float) * spacing_xyz[0]
    y = np.arange(ny, dtype=float) * spacing_xyz[1]
    z = np.arange(nz, dtype=float) * spacing_xyz[2]
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    return (xx, yy, zz), spacing_xyz


def align_to_field_grid(
    volume: np.ndarray,
    field_shape_zyx: tuple[int, int, int],
    field_spacing_xyz: np.ndarray,
    summary: dict,
    name: str,
    *,
    order: int,
) -> np.ndarray:
    """Sample an input- or registration-grid TIFF onto the estimated-field grid.

    All grids share the input image's physical origin. Nearest neighbour is
    required for vessel labels. Continuous Jacobians and vectors use linear
    interpolation. No change is made when a TIFF already matches the field.
    """
    if volume.shape == field_shape_zyx:
        return volume
    input_shape = tuple(summary.get("input_shape_zyx", ()))
    if len(input_shape) != 3:
        raise ValueError("summary.json lacks input_shape_zyx")
    if volume.shape == input_shape:
        source_spacing_zyx = validated_spacing(summary, "input_spacing_zyx_um")
    else:
        # This also handles coarse registration TIFFs with a full-resolution field.
        source_spacing_zyx = validated_spacing(summary, "registration_grid_spacing_xyz_um")[::-1]
    target_spacing_zyx = np.asarray(field_spacing_xyz, dtype=float)[::-1]
    source_extent = (np.asarray(volume.shape) - 1) * source_spacing_zyx
    target_extent = (np.asarray(field_shape_zyx) - 1) * target_spacing_zyx
    tolerance = np.maximum(source_spacing_zyx, target_spacing_zyx) * 1.05
    if np.any(np.abs(source_extent - target_extent) > tolerance):
        raise ValueError(
            f"{name} shape {volume.shape} does not cover estimated field "
            f"{field_shape_zyx} in physical space. Check grid and voxel spacings "
            "in summary.json."
        )
    matrix = np.diag(target_spacing_zyx / source_spacing_zyx)
    return affine_transform(
        volume.astype(np.float32, copy=False),
        matrix=matrix,
        output_shape=field_shape_zyx,
        order=order,
        mode="nearest",
        prefilter=False,
    )


def input_extent_xyz(summary: dict) -> np.ndarray:
    shape_zyx = np.asarray(summary.get("input_shape_zyx", []), dtype=float)
    spacing_zyx = np.asarray(summary.get("input_spacing_zyx_um", []), dtype=float)
    if shape_zyx.shape != (3,) or spacing_zyx.shape != (3,):
        raise ValueError("summary.json lacks valid input shape or input spacing")
    return ((shape_zyx - 1.0) * spacing_zyx)[::-1]


def gt_index_grid(
    summary: dict,
    physical_xyz: tuple[np.ndarray, ...],
    gt_shape_xyz: tuple[int, int, int],
    flips_xyz: tuple[bool, bool, bool],
) -> tuple[np.ndarray, ...]:
    extent_xyz = input_extent_xyz(summary)
    indices = []
    for coordinate, extent, size, flip in zip(
        physical_xyz, extent_xyz, gt_shape_xyz, flips_xyz
    ):
        if extent <= 0 or size <= 1:
            index = np.zeros_like(coordinate)
        else:
            index = coordinate / extent * (size - 1)
        if flip:
            index = (size - 1) - index
        indices.append(index)
    return tuple(indices)


def sample_scalar(data_xyz: np.ndarray, coordinates_xyz: tuple[np.ndarray, ...]) -> np.ndarray:
    return map_coordinates(
        data_xyz,
        coordinates_xyz,
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    ).astype(np.float32)


def sample_ground_truth(
    gt_vector_xyzc: np.ndarray,
    gt_magnitude_xyz: np.ndarray,
    gt_jacobian_xyz: np.ndarray,
    summary: dict,
    estimate_shape_zyx: tuple[int, int, int],
    convention: Convention,
) -> tuple[dict, tuple[np.ndarray, ...], np.ndarray]:
    shapes = {
        tuple(gt_vector_xyzc.shape[:3]),
        tuple(gt_magnitude_xyz.shape),
        tuple(gt_jacobian_xyz.shape),
    }
    if len(shapes) != 1:
        raise ValueError(
            "GT displacement, magnitude, and Jacobian spatial shapes differ: "
            f"{sorted(shapes)}"
        )
    physical_xyz, spacing_xyz = registration_grid(summary, estimate_shape_zyx)
    coordinates = gt_index_grid(
        summary,
        physical_xyz,
        tuple(int(value) for value in gt_vector_xyzc.shape[:3]),
        convention.spatial_flips_xyz,
    )
    components = []
    for component, sign in enumerate(convention.component_signs_xyz):
        components.append(sign * sample_scalar(gt_vector_xyzc[..., component], coordinates))
    dx, dy, dz = components
    vector_magnitude = np.sqrt(dx**2 + dy**2 + dz**2).astype(np.float32)
    return {
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "magnitude": vector_magnitude,
        "supplied_magnitude": sample_scalar(gt_magnitude_xyz, coordinates),
        "supplied_jacobian": sample_scalar(gt_jacobian_xyz, coordinates),
    }, physical_xyz, spacing_xyz


def jacobian_from_field(field: dict, spacing_xyz: np.ndarray) -> np.ndarray:
    """Calculate det(I + grad(u)) for XYZ vectors stored in ZYX arrays."""
    sx, sy, sz = (float(value) for value in spacing_xyz)
    edge_order = 2 if min(field["dx"].shape) >= 3 else 1

    dux_dz, dux_dy, dux_dx = np.gradient(
        field["dx"].astype(np.float64), sz, sy, sx, edge_order=edge_order
    )
    duy_dz, duy_dy, duy_dx = np.gradient(
        field["dy"].astype(np.float64), sz, sy, sx, edge_order=edge_order
    )
    duz_dz, duz_dy, duz_dx = np.gradient(
        field["dz"].astype(np.float64), sz, sy, sx, edge_order=edge_order
    )

    f00 = 1.0 + dux_dx
    f01 = dux_dy
    f02 = dux_dz
    f10 = duy_dx
    f11 = 1.0 + duy_dy
    f12 = duy_dz
    f20 = duz_dx
    f21 = duz_dy
    f22 = 1.0 + duz_dz

    determinant = (
        f00 * (f11 * f22 - f12 * f21)
        - f01 * (f10 * f22 - f12 * f20)
        + f02 * (f10 * f21 - f11 * f20)
    )
    return determinant.astype(np.float32)


def interior_mask(shape: tuple[int, int, int]) -> np.ndarray:
    mask = np.ones(shape, dtype=bool)
    for axis, size in enumerate(shape):
        if size > 2:
            lower = [slice(None)] * 3
            upper = [slice(None)] * 3
            lower[axis] = 0
            upper[axis] = -1
            mask[tuple(lower)] = False
            mask[tuple(upper)] = False
    return mask


def lin_ccc(gt: np.ndarray, estimate: np.ndarray) -> float:
    mean_gt = float(np.mean(gt))
    mean_est = float(np.mean(estimate))
    variance_gt = float(np.var(gt))
    variance_est = float(np.var(estimate))
    covariance = float(np.mean((gt - mean_gt) * (estimate - mean_est)))
    denominator = variance_gt + variance_est + (mean_gt - mean_est) ** 2
    return 2.0 * covariance / denominator if denominator > EPS else np.nan


def comparison_metrics(
    metric: str,
    region: str,
    gt: np.ndarray,
    estimate: np.ndarray,
    mask: np.ndarray,
) -> dict:
    valid = mask & np.isfinite(gt) & np.isfinite(estimate)
    g = gt[valid].astype(float)
    e = estimate[valid].astype(float)
    row = {"region": region, "metric": metric, "n": int(g.size)}
    if not g.size:
        return row
    error = e - g
    row.update(
        {
            "gt_mean": float(np.mean(g)),
            "gt_sd": float(np.std(g, ddof=1)) if g.size > 1 else np.nan,
            "estimated_mean": float(np.mean(e)),
            "estimated_sd": float(np.std(e, ddof=1)) if e.size > 1 else np.nan,
            "error_mean_est_minus_gt": float(np.mean(error)),
            "error_sd": float(np.std(error, ddof=1)) if error.size > 1 else np.nan,
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "p95_absolute_error": float(np.percentile(np.abs(error), 95)),
            "lin_ccc": float(lin_ccc(g, e)),
        }
    )
    if g.size >= 3 and np.std(g) > EPS and np.std(e) > EPS:
        row["pearson_r"] = float(pearsonr(g, e).statistic)
        slope, intercept = np.polyfit(g, e, 1)
        row["slope"] = float(slope)
        row["intercept"] = float(intercept)
    else:
        row.update({"pearson_r": np.nan, "slope": np.nan, "intercept": np.nan})
    return row


def endpoint_error(gt: dict, estimate: dict) -> np.ndarray:
    return np.sqrt(
        (estimate["dx"] - gt["dx"]) ** 2
        + (estimate["dy"] - gt["dy"]) ** 2
        + (estimate["dz"] - gt["dz"]) ** 2
    ).astype(np.float32)


def endpoint_summary(
    region: str,
    endpoint: np.ndarray,
    estimate: dict,
    mask: np.ndarray,
) -> dict:
    valid = mask & np.isfinite(endpoint)
    values = endpoint[valid]
    estimated_magnitude = estimate["magnitude"][valid]
    if not values.size:
        return {"region": region, "n": 0}
    return {
        "region": region,
        "n": int(values.size),
        "endpoint_error_mean_um": float(np.mean(values)),
        "endpoint_error_median_um": float(np.median(values)),
        "endpoint_error_p95_um": float(np.percentile(values, 95)),
        "endpoint_error_rmse_um": float(np.sqrt(np.mean(values**2))),
        "estimated_motion_median_um": float(np.median(estimated_magnitude)),
        "estimated_motion_p95_um": float(np.percentile(estimated_magnitude, 95)),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def representative_z(mask: np.ndarray) -> int:
    return int(np.argmax(np.sum(mask, axis=(1, 2))))


def overlap_rgb(fixed: np.ndarray, moving: np.ndarray) -> np.ndarray:
    if fixed.shape != moving.shape:
        raise ValueError(f"Overlay masks must share a grid: {fixed.shape} vs {moving.shape}")
    from matplotlib.colors import to_rgb

    rgb = np.empty((*fixed.shape, 3), dtype=np.float32)
    rgb[:] = to_rgb(FIGURE_STYLE["mask_background"])
    rgb[fixed & ~moving] = to_rgb(FIGURE_STYLE["baseline_only"])
    rgb[moving & ~fixed] = to_rgb(FIGURE_STYLE["target_only"])
    rgb[fixed & moving] = to_rgb(FIGURE_STYLE["overlap"])
    return rgb


def configure_figures() -> None:
    plt.rcParams.update({
        "font.family": FIGURE_STYLE["font_family"],
        "font.size": FIGURE_STYLE["font_size"],
        "axes.titlesize": FIGURE_STYLE["title_size"],
        "axes.labelcolor": FIGURE_STYLE["ink"],
        "text.color": FIGURE_STYLE["ink"],
        "xtick.color": FIGURE_STYLE["quiet_ink"],
        "ytick.color": FIGURE_STYLE["quiet_ink"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": FIGURE_STYLE["canvas"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def save_figure(fig: plt.Figure, png_path: Path) -> None:
    for extension in FIGURE_STYLE["formats"]:
        if extension not in ("png", "pdf", "svg"):
            raise ValueError(f"Unsupported figure format: {extension}")
        fig.savefig(
            png_path.with_suffix("." + extension),
            dpi=FIGURE_STYLE["dpi"],
            facecolor=FIGURE_STYLE["canvas"],
            bbox_inches="tight",
        )
    plt.close(fig)


def image_extent(shape_zyx: tuple[int, int, int], spacing_xyz: np.ndarray) -> tuple[float, ...]:
    """Pixel edges in µm for origin='lower', keeping physical voxel centres exact."""
    _, ny, nx = shape_zyx
    sx, sy = spacing_xyz[:2]
    return (-sx / 2, (nx - 0.5) * sx, -sy / 2, (ny - 0.5) * sy)


def label_image_axes(ax: plt.Axes) -> None:
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")
    ax.set_aspect("equal", adjustable="box")


def robust_high(values: np.ndarray, percentile: float = 99.0, minimum: float = 1.0) -> float:
    finite = values[np.isfinite(values)]
    return max(float(np.percentile(finite, percentile)) if finite.size else minimum, minimum)


def plot_number(value: float, fmt: str = ".3g") -> str:
    return format(value, fmt) if np.isfinite(value) else "NA"


def plot_main_summary(
    path: Path,
    results_dir: Path,
    gt: dict,
    estimate: dict,
    endpoint: np.ndarray,
    support: np.ndarray,
    jacobian_mask: np.ndarray,
    summary: dict,
    spacing_xyz: np.ndarray,
) -> None:
    shape = estimate["dx"].shape
    baseline_native = read_tiff(require_file(results_dir, "baseline_signed_distance_um.tif")) <= 0
    target_native = read_tiff(require_file(results_dir, "target_signed_distance_um.tif")) <= 0
    registered_native = read_tiff(
        require_file(results_dir, "registered_target_mask.tif"), np.uint8
    ) > 0
    baseline = align_to_field_grid(
        baseline_native, shape, spacing_xyz, summary, "Baseline mask", order=0
    ) > 0
    target = align_to_field_grid(
        target_native, shape, spacing_xyz, summary, "Target mask", order=0
    ) > 0
    registered = align_to_field_grid(
        registered_native, shape, spacing_xyz, summary, "Registered target mask", order=0
    ) > 0
    z = representative_z(baseline) if np.any(baseline) else baseline.shape[0] // 2
    extent = image_extent(shape, spacing_xyz)

    fig, axes = plt.subplots(
        3, 3, figsize=FIGURE_STYLE["main_size_inches"], constrained_layout=True
    )
    for ax, moving_mask, title in (
        (axes[0, 0], target, "A  Before registration"),
        (axes[0, 1], registered, "B  After registration"),
    ):
        ax.imshow(overlap_rgb(baseline[z], moving_mask[z]), origin="lower",
                  extent=extent, interpolation="nearest")
        ax.set_title(title)
        label_image_axes(ax)
    axes[0, 2].axis("off")
    dice_text = (
        "C  Whole-volume Dice\n\n"
        f"Before              {float(summary.get('dice_before', np.nan)):.3f}\n"
        f"After rigid         {float(summary.get('dice_after_rigid', np.nan)):.3f}\n"
        f"Final                  {float(summary.get('dice_after', np.nan)):.3f}"
    )
    axes[0, 2].text(
        0.04, 0.97, dice_text, va="top", ha="left", transform=axes[0, 2].transAxes,
        fontsize=FIGURE_STYLE["font_size"], linespacing=1.5,
    )
    from matplotlib.patches import Patch

    axes[0, 2].legend(
        handles=[
            Patch(facecolor=FIGURE_STYLE["baseline_only"], label="Baseline only"),
            Patch(facecolor=FIGURE_STYLE["target_only"], label="Target only"),
            Patch(facecolor=FIGURE_STYLE["overlap"], edgecolor=FIGURE_STYLE["quiet_ink"],
                  label="Shared vessels"),
        ],
        loc="upper left", bbox_to_anchor=(0.03, 0.58), frameon=False,
    )
    axes[0, 2].text(
        0.04, 0.25, "Masks shown on the displacement grid.\n"
        "Dice values come from summary.json.",
        va="top", transform=axes[0, 2].transAxes,
        color=FIGURE_STYLE["quiet_ink"],
    )

    magnitude_high = robust_high(
        np.concatenate((gt["magnitude"][support], estimate["magnitude"][support])),
        98,
        0.1,
    )
    epe_high = robust_high(endpoint[support], 98, 0.1)
    image_specs = [
        (gt["magnitude"][z], "D  Ground-truth magnitude", "magnitude_cmap", 0, magnitude_high),
        (estimate["magnitude"][z], "E  Estimated magnitude", "magnitude_cmap", 0, magnitude_high),
        (endpoint[z], "F  Vector endpoint error", "endpoint_cmap", 0, epe_high),
    ]
    for ax, (image, title, cmap_key, vmin, vmax) in zip(axes[1], image_specs):
        shown = np.where(support[z], image, np.nan)
        cmap = plt.get_cmap(FIGURE_STYLE[cmap_key]).copy()
        cmap.set_bad("#ECEFF1")
        artist = ax.imshow(shown, origin="lower", extent=extent,
                           cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title)
        label_image_axes(ax)
        fig.colorbar(artist, ax=ax, shrink=0.78, label="µm")

    jac_values = np.concatenate(
        (gt["jacobian"][jacobian_mask], estimate["jacobian"][jacobian_mask])
    )
    jac_deviation = robust_high(np.abs(jac_values - 1.0), 98, 0.05)
    jac_error = estimate["jacobian"] - gt["jacobian"]
    jac_error_limit = robust_high(np.abs(jac_error[jacobian_mask]), 98, 0.05)
    jac_specs = [
        (gt["jacobian"][z], "G  Ground-truth Jacobian", 1 - jac_deviation, 1 + jac_deviation),
        (estimate["jacobian"][z], "H  Estimated Jacobian", 1 - jac_deviation, 1 + jac_deviation),
        (jac_error[z], "I  Jacobian error", -jac_error_limit, jac_error_limit),
    ]
    jac_cmap = plt.get_cmap(FIGURE_STYLE["jacobian_cmap"]).copy()
    jac_cmap.set_bad("#ECEFF1")
    for ax, (image, title, vmin, vmax) in zip(axes[2], jac_specs):
        shown = np.where(jacobian_mask[z], image, np.nan)
        artist = ax.imshow(shown, origin="lower", extent=extent,
                           cmap=jac_cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(title)
        label_image_axes(ax)
        fig.colorbar(artist, ax=ax, shrink=0.78, label="det F")

    fig.suptitle(
        f"Registration and ground-truth validation  |  Z = {z * spacing_xyz[2]:.1f} µm",
        fontsize=FIGURE_STYLE["title_size"] + 2,
    )
    save_figure(fig, path)


def plot_parity(
    path: Path,
    gt: dict,
    estimate: dict,
    region_mask: np.ndarray,
    metrics: list[dict],
    max_points: int,
    moving_threshold_um: float,
) -> None:
    fig, axes = plt.subplots(
        2, 3, figsize=FIGURE_STYLE["parity_size_inches"], constrained_layout=True
    )
    names = ("dx", "dy", "dz", "magnitude", "jacobian")
    titles = (
        "A  X displacement", "B  Y displacement", "C  Z displacement",
        "D  Vector magnitude", "E  Jacobian determinant",
    )
    lookup = {(row["region"], row["metric"]): row for row in metrics}
    rng = np.random.default_rng(RANDOM_SEED)

    for ax, name, title in zip(axes.ravel(), names, titles):
        valid = region_mask & np.isfinite(gt[name]) & np.isfinite(estimate[name])
        indices = np.flatnonzero(valid)
        if max_points > 0 and indices.size > max_points:
            indices = rng.choice(indices, max_points, replace=False)
        g = gt[name].ravel()[indices]
        e = estimate[name].ravel()[indices]
        if g.size:
            values = np.concatenate((g, e))
            min_span = FIGURE_STYLE[
                "parity_min_span_jacobian" if name == "jacobian" else "parity_min_span_um"
            ]
            ax.scatter(
                g, e,
                s=FIGURE_STYLE["parity_point_size"],
                alpha=FIGURE_STYLE["parity_point_alpha"],
                marker=FIGURE_STYLE["parity_point_marker"],
                color=FIGURE_STYLE["parity_point_color"],
                edgecolors="none", rasterized=True, zorder=2,
            )
            if np.ptp(values) < min_span / 10:
                ax.text(0.04, 0.96, "Near-constant field", va="top",
                        transform=ax.transAxes, color=FIGURE_STYLE["quiet_ink"])
            low, high = float(np.min(values)), float(np.max(values))
            if not np.isfinite(low) or not np.isfinite(high):
                raise ValueError(f"Non-finite parity range for {name}")
            if name == "jacobian":
                low, high = 0.2, 1.3
                ax.set_xticks(np.arange(0, 1.41, 0.2))
                ax.set_yticks(np.arange(0, 1.41, 0.2))
            else:
                if  high - low < min_span:
                    centre = (low + high) / 2
                    low, high = centre - min_span / 2, centre + min_span / 2
                    margin = 0.06 * (high - low)
                    low -= margin
                    high += margin
            ax.plot(
                (low, high), (low, high), color=FIGURE_STYLE["identity_color"],
                linestyle="--", linewidth=1.15, label="Identity", zorder=4,
            )
            ax.set_xlim(low, 10.0 if name == "magnitude" else high)
            ax.set_ylim(low, high)
        else:
            ax.text(0.5, 0.5, "No moving voxels", transform=ax.transAxes,
                    ha="center", va="center")
        row = lookup.get(("moving", name), {})
        annotation = (
            f"Pearson r = {plot_number(row.get('pearson_r', np.nan), '.3f')}\n"
            f"CCC = {plot_number(row.get('lin_ccc', np.nan), '.3f')}\n"
            f"Bias = {plot_number(row.get('error_mean_est_minus_gt', np.nan))}\n"
            f"RMSE = {plot_number(row.get('rmse', np.nan))}"
        )
        ax.text(
            0.97, 0.04, annotation, transform=ax.transAxes, va="bottom", ha="right",
            fontsize=FIGURE_STYLE["font_size"] - 1,
            bbox={"facecolor": FIGURE_STYLE["annotation_background"],
                  "alpha": 0.94, "edgecolor": "none", "pad": 4},
        )
        ax.set_title(title)
        unit = "" if name == "jacobian" else " (µm)"
        ax.set_xlabel("Ground truth" + unit)
        ax.set_ylabel("Estimated" + unit)
        ax.set_aspect("equal", adjustable="box")
    note = axes.ravel()[-1]
    note.axis("off")
    note.text(
        0.03, 0.97,
        "F  Sample and statistics\n\n"
        f"Moving supported voxels: {int(np.sum(region_mask)):,}\n"
        f"GT displacement ≥ {moving_threshold_um:g} µm\n"
        "Each dot represents one spatial voxel.\n"
        + (f"At most {max_points:,} plotted per panel\n\n" if max_points else
           "All eligible voxels plotted\n\n")
        +
        "Bias = estimated − ground truth\n"
        "All reported metrics use all eligible voxels.\n"
        "Dashed line: identity.",
        va="top", transform=note.transAxes, linespacing=1.6,
    )
    fig.suptitle("Ground truth versus estimated motion in the moving region",
                 fontsize=FIGURE_STYLE["title_size"] + 2)
    save_figure(fig, path)


def sampled_voxel_indices(mask: np.ndarray, max_points: int) -> np.ndarray:
    indices = np.flatnonzero(mask)
    if max_points and indices.size > max_points:
        indices = np.random.default_rng(RANDOM_SEED).choice(
            indices, size=max_points, replace=False
        )
    return indices


def plot_position_errors(
    path: Path,
    physical_xyz: tuple[np.ndarray, ...],
    gt: dict,
    estimate: dict,
    mask: np.ndarray,
    max_points: int,
    threshold_um: float,
) -> None:
    """Nine signed component errors versus baseline X, Y, and Z position."""
    indices = sampled_voxel_indices(mask, max_points)
    components = (("dx", "X"), ("dy", "Y"), ("dz", "Z"))
    positions = [coordinate.ravel()[indices] for coordinate in physical_xyz]
    position_ranges = (
        float(physical_xyz[0][0, 0, -1]),
        float(physical_xyz[1][0, -1, 0]),
        float(physical_xyz[2][-1, 0, 0]),
    )
    fig, axes = plt.subplots(
        3, 3, figsize=FIGURE_STYLE["position_size_inches"],
        sharex="col", sharey="row", constrained_layout=True,
    )
    for row, (key, component) in enumerate(components):
        error = (estimate[key].ravel()[indices] - gt[key].ravel()[indices])
        half_range = max(float(np.max(np.abs(error))) * 1.05, 0.05) if error.size else 0.05
        for col, position in enumerate(positions):
            ax = axes[row, col]
            if error.size:
                ax.scatter(
                    position, error,
                    s=FIGURE_STYLE["position_point_size"],
                    alpha=FIGURE_STYLE["position_point_alpha"],
                    marker=FIGURE_STYLE["parity_point_marker"],
                    color=FIGURE_STYLE["parity_point_color"],
                    edgecolors="none", rasterized=True,
                )
            else:
                ax.text(0.5, 0.5, "No eligible voxels", ha="center", va="center",
                        transform=ax.transAxes)
            ax.axhline(0, color=FIGURE_STYLE["identity_color"], linewidth=0.9)
            ax.set_ylim(-half_range, half_range)
            xmax = position_ranges[col]
            ax.set_xlim(-0.02 * max(xmax, 1), xmax + 0.02 * max(xmax, 1))
            if row == 0:
                ax.set_title(f"Baseline {('X', 'Y', 'Z')[col]} position")
            if row == 2:
                ax.set_xlabel(f"{('X', 'Y', 'Z')[col]} (µm)")
            if col == 0:
                ax.set_ylabel(f"Estimated − GT {component} (µm)")
    fig.suptitle(
        "Signed component error versus baseline position\n"
        f"GT motion ≥ {threshold_um:g} µm; {indices.size:,} of {int(mask.sum()):,} "
        "supported voxels shown",
        fontsize=FIGURE_STYLE["title_size"] + 1,
    )
    save_figure(fig, path)


def plot_error_histograms(
    path: Path,
    gt: dict,
    estimate: dict,
    mask: np.ndarray,
    threshold_um: float,
) -> None:
    """Histograms of estimated minus GT components and vector magnitude."""
    fig, axes = plt.subplots(
        2, 2, figsize=FIGURE_STYLE["histogram_size_inches"],
        constrained_layout=True,
    )
    panels = (("dx", "A  X error"), ("dy", "B  Y error"),
              ("dz", "C  Z error"), ("magnitude", "D  Magnitude error"))
    for ax, (key, title) in zip(axes.ravel(), panels):
        error = (estimate[key][mask] - gt[key][mask]).astype(np.float64)
        if error.size:
            #half_range = max(float(np.max(np.abs(error))) * 1.05, 0.05)
            half_range=7
            ax.hist(
                error, bins=FIGURE_STYLE["histogram_bins"],
                range=(-half_range, half_range),
                color=FIGURE_STYLE["histogram_color"],
                edgecolor=FIGURE_STYLE["histogram_edge_color"], linewidth=0.35,
            )
        else:
            ax.text(0.5, 0.5, "No eligible voxels", ha="center", va="center",
                    transform=ax.transAxes)
        ax.axvline(0, color=FIGURE_STYLE["identity_color"], linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Estimated − ground truth (µm)")
        ax.set_ylabel("Voxel count")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    fig.suptitle(
        f"Signed error distributions  |  GT motion ≥ {threshold_um:g} µm, "
        f"n = {int(mask.sum()):,} supported voxels",
        fontsize=FIGURE_STYLE["title_size"] + 1,
    )
    save_figure(fig, path)


def plot_magnitude_bland_altman(
    path: Path,
    gt: dict,
    estimate: dict,
    mask: np.ndarray,
    max_points: int,
    threshold_um: float,
) -> dict:
    """Descriptive magnitude agreement: mean difference ± 1.96 voxelwise SD."""
    gt_magnitude = gt["magnitude"][mask].astype(np.float64)
    estimated_magnitude = estimate["magnitude"][mask].astype(np.float64)
    difference = estimated_magnitude - gt_magnitude
    average = (estimated_magnitude + gt_magnitude) / 2
    n = int(difference.size)
    bias = float(np.mean(difference)) if n else np.nan
    sd = float(np.std(difference, ddof=1)) if n > 1 else np.nan
    lower = bias - 1.96 * sd
    upper = bias + 1.96 * sd
    stats = {
        "region": "supported_GT_motion_above_figure_threshold",
        "gt_motion_threshold_um": threshold_um,
        "n_voxels": n,
        "bias_est_minus_gt_um": bias,
        "difference_sd_um": sd,
        "lower_95_percent_limit_um": lower,
        "upper_95_percent_limit_um": upper,
    }

    fig, ax = plt.subplots(
        figsize=FIGURE_STYLE["bland_altman_size_inches"], constrained_layout=True
    )
    if n:
        indices = np.arange(n)
        if max_points and n > max_points:
            indices = np.random.default_rng(RANDOM_SEED).choice(
                n, size=max_points, replace=False
            )
        ax.scatter(
            average[indices], difference[indices],
            s=FIGURE_STYLE["parity_point_size"],
            alpha=FIGURE_STYLE["parity_point_alpha"],
            marker=FIGURE_STYLE["parity_point_marker"],
            color=FIGURE_STYLE["parity_point_color"],
            edgecolors="none", rasterized=True,
        )
        ax.axhline(0, color=FIGURE_STYLE["quiet_ink"], linewidth=0.8, alpha=0.7)
        ax.axhline(bias, color=FIGURE_STYLE["bias_line_color"], linewidth=1.5,
                   label=f"Mean bias: {bias:.3g} µm")
        if n > 1:
            ax.axhline(lower, color=FIGURE_STYLE["agreement_line_color"],
                       linestyle="--", linewidth=1.2,
                       label=f"Lower limit: {lower:.3g} µm")
            ax.axhline(upper, color=FIGURE_STYLE["agreement_line_color"],
                       linestyle="--", linewidth=1.2,
                       label=f"Upper limit: {upper:.3g} µm")
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
        xlow, xhigh = float(np.min(average)), float(np.max(average))
        xmargin = max((xhigh - xlow) * 0.04, 0.02)
        ax.set_xlim(xlow - xmargin, xhigh + xmargin)
        y_values = np.array([np.min(difference), np.max(difference), 0, bias, lower, upper])
        y_values = y_values[np.isfinite(y_values)]
        ylimit = max(float(np.max(np.abs(y_values))) * 1.10, 0.05)
        ax.set_ylim(-ylimit, ylimit)
    else:
        ax.text(0.5, 0.5, "No eligible voxels", ha="center", va="center",
                transform=ax.transAxes)
    ax.set_xlabel("Mean of estimated and GT magnitude (µm)")
    ax.set_ylabel("Estimated − GT magnitude (µm)")
    fig.suptitle(
        "Bland–Altman agreement for displacement magnitude\n"
        f"GT motion ≥ {threshold_um:g} µm; n = {n:,} supported voxels",
        fontsize=FIGURE_STYLE["title_size"] + 1,
    )
    save_figure(fig, path)
    return stats


def plot_jacobian_diagnostic(
    path: Path,
    gt: dict,
    estimate: dict,
    saved_residual_jacobian: np.ndarray,
    recomputed_residual_jacobian: np.ndarray | None,
    mask: np.ndarray,
    spacing_xyz: np.ndarray,
) -> None:
    slice_scores = np.zeros(mask.shape[0], dtype=float)
    for z_index in range(mask.shape[0]):
        values = gt["jacobian"][z_index][mask[z_index]]
        if values.size:
            slice_scores[z_index] = values.size * float(np.std(values))
    z = int(np.argmax(slice_scores)) if np.any(slice_scores > 0) else mask.shape[0] // 2
    fig, axes = plt.subplots(
        2, 3, figsize=FIGURE_STYLE["diagnostic_size_inches"], constrained_layout=True
    )
    extent = image_extent(mask.shape, spacing_xyz)
    panels = [
        (gt["supplied_jacobian"][z], "A  Supplied ground truth", False),
        (gt["jacobian"][z], "B  Recomputed ground truth", False),
        ((gt["supplied_jacobian"] - gt["jacobian"])[z], "C  Supplied − recomputed", True),
        (saved_residual_jacobian[z], "D  Saved local field", False),
        (estimate["jacobian"][z], "E  Recomputed full field", False),
        (
            (saved_residual_jacobian - recomputed_residual_jacobian)[z]
            if recomputed_residual_jacobian is not None
            else np.full(mask[z].shape, np.nan),
            "F  Saved − recomputed local", True,
        ),
    ]
    deviations = np.concatenate([
        np.abs(array[mask[z]] - 1) for array, _, is_difference in panels
        if not is_difference and np.any(mask[z])
    ]) if np.any(mask[z]) else np.array([])
    common_limit = robust_high(deviations, 98, 0.02)
    cmap = plt.get_cmap(FIGURE_STYLE["jacobian_cmap"]).copy()
    cmap.set_bad("#ECEFF1")
    for ax, (image, title, is_difference) in zip(axes.ravel(), panels):
        shown = np.where(mask[z], image, np.nan)
        if is_difference:
            limit = robust_high(np.abs(shown), 98, 0.02)
            vmin, vmax = -limit, limit
        else:
            vmin, vmax = 1 - common_limit, 1 + common_limit
        artist = ax.imshow(shown, origin="lower", extent=extent, cmap=cmap,
                           vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title)
        label_image_axes(ax)
        fig.colorbar(artist, ax=ax, shrink=0.76, label="Δ det F" if is_difference else "det F")
    fig.suptitle(f"Jacobian file consistency  |  Z = {z * spacing_xyz[2]:.1f} µm",
                 fontsize=FIGURE_STYLE["title_size"] + 2)
    save_figure(fig, path)


def format_number(value: float, digits: int = 3) -> str:
    return "NA" if not np.isfinite(value) else f"{value:.{digits}f}"


def write_text_report(
    path: Path,
    field_source: str,
    convention: Convention,
    registration_summary: dict,
    metrics: list[dict],
    endpoint_rows: list[dict],
    diagnostic_rows: list[dict],
    moving_threshold: float,
    figure_threshold: float,
    bland_altman_stats: dict,
) -> None:
    lookup = {(row["region"], row["metric"]): row for row in metrics}
    moving_endpoint = next(row for row in endpoint_rows if row["region"] == "moving")
    lines = [
        "SIMPLE ED-STYLE GROUND-TRUTH VALIDATION",
        "=======================================",
        "",
        f"Script version: {SCRIPT_VERSION}",
        f"Estimated field: {field_source}",
        f"GT convention: {convention.name}",
        f"Moving-region threshold: GT magnitude >= {moving_threshold:g} um",
        "",
        "REGISTRATION OVERLAP",
        "--------------------",
        f"Dice before registration: {format_number(float(registration_summary.get('dice_before', np.nan)))}",
        f"Dice after rigid correction: {format_number(float(registration_summary.get('dice_after_rigid', np.nan)))}",
        f"Dice after final registration: {format_number(float(registration_summary.get('dice_after', np.nan)))}",
        "",
        "MOVING-REGION DISPLACEMENT ERRORS",
        "---------------------------------",
    ]
    for name, unit in (("dx", "um"), ("dy", "um"), ("dz", "um"), ("magnitude", "um")):
        row = lookup.get(("moving", name), {})
        lines.append(
            f"{name.upper():>9}: error mean {format_number(float(row.get('error_mean_est_minus_gt', np.nan)))} {unit}, "
            f"error SD {format_number(float(row.get('error_sd', np.nan)))} {unit}, "
            f"RMSE {format_number(float(row.get('rmse', np.nan)))} {unit}, "
            f"r {format_number(float(row.get('pearson_r', np.nan)))}, "
            f"CCC {format_number(float(row.get('lin_ccc', np.nan)))}"
        )
    lines.extend(
        [
            "",
            "VECTOR ENDPOINT ERROR",
            "---------------------",
            f"Median: {format_number(float(moving_endpoint.get('endpoint_error_median_um', np.nan)))} um",
            f"P95: {format_number(float(moving_endpoint.get('endpoint_error_p95_um', np.nan)))} um",
            f"RMSE: {format_number(float(moving_endpoint.get('endpoint_error_rmse_um', np.nan)))} um",
            "",
            "JACOBIAN FROM MATCHED VECTOR FIELDS",
            "-----------------------------------",
        ]
    )
    jac = lookup.get(("moving", "jacobian"), {})
    lines.append(
        f"Error mean {format_number(float(jac.get('error_mean_est_minus_gt', np.nan)))}, "
        f"error SD {format_number(float(jac.get('error_sd', np.nan)))}, "
        f"RMSE {format_number(float(jac.get('rmse', np.nan)))}, "
        f"r {format_number(float(jac.get('pearson_r', np.nan)))}, "
        f"CCC {format_number(float(jac.get('lin_ccc', np.nan)))}"
    )
    lines.extend(["", "JACOBIAN CONSISTENCY CHECKS", "---------------------------"])
    for row in diagnostic_rows:
        lines.append(
            f"{row['comparison']}: RMSE {format_number(float(row.get('rmse', np.nan)))}, "
            f"CCC {format_number(float(row.get('lin_ccc', np.nan)))}"
        )
    lines.extend([
        "",
        f"ADDITIONAL FIGURES: GT MAGNITUDE >= {figure_threshold:g} um",
        "----------------------------------------------------",
        "Signed component errors versus baseline X/Y/Z position and four error histograms.",
        f"Magnitude Bland-Altman: n={bland_altman_stats['n_voxels']}, "
        f"bias {format_number(bland_altman_stats['bias_est_minus_gt_um'])} um, "
        "descriptive voxelwise 95% limits "
        f"[{format_number(bland_altman_stats['lower_95_percent_limit_um'])}, "
        f"{format_number(bland_altman_stats['upper_95_percent_limit_um'])}] um.",
    ])
    lines.extend(
        [
            "",
            "INTERPRETATION",
            "--------------",
            "Dice measures vessel-mask overlap. It does not uniquely determine the displacement field.",
            "The displacement comparison tests whether the recovered point motion matches the known motion.",
            "The Jacobian comparison is secondary because spatial derivatives amplify local vector errors.",
            "The saved version-2 Jacobian describes residual non-rigid deformation, not the full transform.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = select_paths(parse_args())
    configure_figures()
    results_dir = args.results_dir.expanduser().resolve()
    output_dir = (args.output_dir or results_dir / "simple_Ed_GT_validation").expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output folder is not empty: {output_dir}\n"
            "Choose another output folder or add --overwrite."
        )

    summary_path = require_file(results_dir, "summary.json")
    with summary_path.open("r", encoding="utf-8") as handle:
        registration_summary = json.load(handle)

    estimate, field_source = load_estimated_full_field(results_dir, registration_summary)
    shape = estimate["dx"].shape
    estimated_spacing_xyz = field_spacing_xyz(registration_summary, shape)
    support = align_to_field_grid(
        read_tiff(require_file(results_dir, "vessel_support_mask.tif"), np.uint8) > 0,
        shape, estimated_spacing_xyz, registration_summary, "Vessel support mask", order=0,
    ) > 0

    gt_vector, gt_vector_meta = load_gt_vector(args.gt_displacement, args.gt_vector_axis)
    gt_magnitude, gt_magnitude_meta = load_gt_scalar(args.gt_magnitude)
    gt_jacobian, gt_jacobian_meta = load_gt_scalar(args.gt_jacobian)
    convention = CONVENTIONS[args.convention]
    gt, physical_xyz, spacing_xyz = sample_ground_truth(
        gt_vector,
        gt_magnitude,
        gt_jacobian,
        registration_summary,
        shape,
        convention,
    )

    # Primary Jacobians. Both use the same field direction, grid, spacing, and code.
    estimate["jacobian"] = jacobian_from_field(estimate, spacing_xyz)
    gt["jacobian"] = jacobian_from_field(gt, spacing_xyz)

    finite_vectors = support.copy()
    for name in ("dx", "dy", "dz", "magnitude"):
        finite_vectors &= np.isfinite(gt[name]) & np.isfinite(estimate[name])
    jacobian_mask = (
        support
        & interior_mask(shape)
        & np.isfinite(gt["jacobian"])
        & np.isfinite(estimate["jacobian"])
    )
    if not np.any(finite_vectors):
        raise ValueError("No finite GT and estimated vectors overlap inside vessel support")

    moving = finite_vectors & (gt["magnitude"] >= args.moving_threshold_um)
    stationary = finite_vectors & (gt["magnitude"] < args.moving_threshold_um)
    figure_mask = finite_vectors & (
        gt["magnitude"] >= args.figure_motion_threshold_um
    )
    moving_jacobian = jacobian_mask & (gt["magnitude"] >= args.moving_threshold_um)
    stationary_jacobian = jacobian_mask & (gt["magnitude"] < args.moving_threshold_um)
    regions = {
        "supported": finite_vectors,
        "moving": moving,
        "stationary": stationary,
    }
    jacobian_regions = {
        "supported": jacobian_mask,
        "moving": moving_jacobian,
        "stationary": stationary_jacobian,
    }

    endpoint = endpoint_error(gt, estimate)
    metrics: list[dict] = []
    endpoint_rows: list[dict] = []
    for region, mask in regions.items():
        for name in ("dx", "dy", "dz", "magnitude"):
            metrics.append(comparison_metrics(name, region, gt[name], estimate[name], mask))
        metrics.append(
            comparison_metrics(
                "jacobian",
                region,
                gt["jacobian"],
                estimate["jacobian"],
                jacobian_regions[region],
            )
        )
        endpoint_rows.append(endpoint_summary(region, endpoint, estimate, mask))

    # Diagnostic 1: Does the supplied GT magnitude agree with the GT vectors?
    diagnostic_rows = [
        comparison_metrics(
            "GT_magnitude_consistency",
            "supported",
            gt["magnitude"],
            gt["supplied_magnitude"],
            finite_vectors,
        ),
        comparison_metrics(
            "GT_jacobian_consistency",
            "supported",
            gt["jacobian"],
            gt["supplied_jacobian"],
            jacobian_mask,
        ),
    ]
    diagnostic_rows[0]["comparison"] = "Supplied GT magnitude versus magnitude from GT vectors"
    diagnostic_rows[1]["comparison"] = "Supplied GT Jacobian versus Jacobian from GT vectors"

    saved_residual_jacobian = align_to_field_grid(
        read_tiff(require_file(results_dir, "jacobian_determinant.tif")),
        shape, spacing_xyz, registration_summary, "Saved Jacobian", order=1,
    )
    recomputed_residual_jacobian = None
    residual_names = {
        "dx": results_dir / "displacement_dx_um.tif",
        "dy": results_dir / "displacement_dy_um.tif",
        "dz": results_dir / "displacement_dz_um.tif",
    }
    if all(path.is_file() for path in residual_names.values()):
        residual = {
            name: align_to_field_grid(
                read_tiff(path), shape, spacing_xyz, registration_summary,
                f"Residual {name}", order=1,
            )
            for name, path in residual_names.items()
        }
        recomputed_residual_jacobian = jacobian_from_field(residual, spacing_xyz)
        residual_check = comparison_metrics(
            "saved_residual_jacobian_consistency",
            "supported",
            recomputed_residual_jacobian,
            saved_residual_jacobian,
            jacobian_mask,
        )
        residual_check["comparison"] = "Saved residual Jacobian versus recomputed residual Jacobian"
        diagnostic_rows.append(residual_check)

    write_csv(output_dir / "01_field_validation_metrics.csv", metrics)
    write_csv(output_dir / "02_vector_endpoint_error_summary.csv", endpoint_rows)
    write_csv(output_dir / "03_jacobian_and_GT_file_checks.csv", diagnostic_rows)

    plot_main_summary(
        output_dir / "01_what_the_registration_recovered.png",
        results_dir,
        gt,
        estimate,
        endpoint,
        support,
        jacobian_mask,
        registration_summary,
        spacing_xyz,
    )
    plot_parity(
        output_dir / "02_Ed_style_parity_plots.png",
        gt,
        estimate,
        moving,
        metrics,
        args.max_plot_points,
        args.moving_threshold_um,
    )
    plot_jacobian_diagnostic(
        output_dir / "03_Jacobian_diagnostic.png",
        gt,
        estimate,
        saved_residual_jacobian,
        recomputed_residual_jacobian,
        jacobian_mask,
        spacing_xyz,
    )
    plot_position_errors(
        output_dir / "04_component_error_vs_position.png",
        physical_xyz, gt, estimate, figure_mask,
        args.max_plot_points, args.figure_motion_threshold_um,
    )
    plot_error_histograms(
        output_dir / "05_signed_error_histograms.png",
        gt, estimate, figure_mask, args.figure_motion_threshold_um,
    )
    bland_altman_stats = plot_magnitude_bland_altman(
        output_dir / "06_magnitude_bland_altman.png",
        gt, estimate, figure_mask,
        args.max_plot_points, args.figure_motion_threshold_um,
    )
    write_csv(output_dir / "04_magnitude_bland_altman_summary.csv", [bland_altman_stats])

    write_tiff(output_dir / "GT_magnitude_on_registration_grid.tif", gt["magnitude"])
    write_tiff(output_dir / "estimated_full_magnitude_um.tif", estimate["magnitude"])
    write_tiff(output_dir / "vector_endpoint_error_um.tif", endpoint)
    write_tiff(output_dir / "GT_Jacobian_recomputed_on_registration_grid.tif", gt["jacobian"])
    write_tiff(output_dir / "estimated_full_Jacobian_recomputed.tif", estimate["jacobian"])
    write_tiff(
        output_dir / "Jacobian_error_estimated_minus_GT.tif",
        estimate["jacobian"] - gt["jacobian"],
    )

    write_text_report(
        output_dir / "validation_report_for_Ed.txt",
        field_source,
        convention,
        registration_summary,
        metrics,
        endpoint_rows,
        diagnostic_rows,
        args.moving_threshold_um,
        args.figure_motion_threshold_um,
        bland_altman_stats,
    )

    metadata = {
        "script_version": SCRIPT_VERSION,
        "field_source": field_source,
        "field_direction": "baseline coordinate -> corresponding target coordinate",
        "coordinate_convention": {
            "name": convention.name,
            "spatial_flips_xyz": list(convention.spatial_flips_xyz),
            "component_signs_xyz": list(convention.component_signs_xyz),
        },
        "estimate_shape_zyx": list(shape),
        "spacing_xyz_um": spacing_xyz.tolist(),
        "moving_threshold_um": float(args.moving_threshold_um),
        "figure_motion_threshold_um": float(args.figure_motion_threshold_um),
        "figure_motion_voxels": int(np.sum(figure_mask)),
        "magnitude_bland_altman": bland_altman_stats,
        "supported_points": int(np.sum(finite_vectors)),
        "moving_points": int(np.sum(moving)),
        "stationary_points": int(np.sum(stationary)),
        "jacobian_points": int(np.sum(jacobian_mask)),
        "ground_truth_files": {
            "displacement": gt_vector_meta,
            "magnitude": gt_magnitude_meta,
            "jacobian": gt_jacobian_meta,
        },
        "registration_summary": registration_summary,
        "figure_style": FIGURE_STYLE,
    }
    with (output_dir / "validation_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=True)

    moving_lookup = {
        row["metric"]: row for row in metrics if row["region"] == "moving"
    }
    moving_endpoint = next(row for row in endpoint_rows if row["region"] == "moving")
    print("\nSimple Ed-style validation finished.")
    print(f"Results: {output_dir}")
    print(f"Estimated field: {field_source}")
    print(f"Moving supported points: {np.sum(moving):,}")
    for name in ("dx", "dy", "dz", "magnitude", "jacobian"):
        row = moving_lookup[name]
        print(
            f"{name:>9s}: error mean={row.get('error_mean_est_minus_gt', np.nan):.4g}, "
            f"error SD={row.get('error_sd', np.nan):.4g}, "
            f"RMSE={row.get('rmse', np.nan):.4g}, "
            f"CCC={row.get('lin_ccc', np.nan):.4f}"
        )
    print(
        "Endpoint error: "
        f"median={moving_endpoint.get('endpoint_error_median_um', np.nan):.4g} um, "
        f"P95={moving_endpoint.get('endpoint_error_p95_um', np.nan):.4g} um"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
