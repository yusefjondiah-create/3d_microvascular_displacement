#!/usr/bin/env python3
"""Test Jacobian agreement after matched physical smoothing of displacement.

WHY THIS SCRIPT EXISTS
======================
The Jacobian determinant is a spatial derivative of displacement. Small local
errors in a recovered displacement field can therefore create large voxelwise
Jacobian errors even when the registered vessel masks have high Dice overlap.

This script performs a transparent scale-space test:

1. Load the FULL estimated baseline-to-target displacement field.
2. Resample the synthetic ground-truth displacement onto the same grid.
3. Apply the same Gaussian smoothing scale to both vector fields.
4. Recompute both Jacobians with the same derivative implementation.
5. Compare the Jacobians inside moving vessel support at every scale.

The default smoothing scales are 0, 2, 4, and 6 micrometres. A value of zero is
the unsmoothed reference. Each positive value is Gaussian sigma in physical
units, not voxels. For anisotropic grids the program converts sigma separately
for Z, Y, and X before filtering.

IMPORTANT INTERPRETATION
========================
Smoothing does not repair a wrong displacement field. It asks a different and
scientifically useful question: at what physical neighbourhood size, if any,
does local volume-change agreement become accurate and stable? Report the scale
with every regional Jacobian result. Do not describe a smoothed Jacobian as a
voxelwise measurement.

This script uses ``combined_displacement_*.tif`` for version-2 registration
results because synthetic GT describes the full baseline-to-target transform.
The ordinary ``displacement_*.tif`` files in version 2 contain only residual
non-rigid motion after rigid correction.

RUN
===
File-dialog mode:

    python jacobian_physical_smoothing_sweep.py

Command-line mode:

    python jacobian_physical_smoothing_sweep.py \
        REGISTRATION_RESULTS_FOLDER \
        GT_DISPLACEMENT.nii.gz \
        GT_MAGNITUDE.nii.gz \
        GT_JACOBIAN.nii.gz

Useful options:

    --scales-um 0 1 2 4 6 8
    --moving-threshold-um 0.25
    --convention ed
    --output-dir MY_OUTPUT_FOLDER
    --overwrite

OUTPUTS
=======
* ``01_Jacobian_smoothing_sweep_metrics.csv``: all numerical results.
* ``02_Jacobian_accuracy_vs_scale.png``: accuracy and stability curves.
* ``03_Jacobian_maps_across_scales.png``: matched GT, estimate, and error maps.
* ``04_recommended_scale_validation.png``: parity and agreement at the selected
  regional scale.
* ``selected_*_Jacobian.tif``: the matched regional-scale Jacobian fields.
* ``Jacobian_smoothing_report.txt``: plain-language summary and warnings.
* ``Jacobian_smoothing_metadata.json``: complete settings and provenance.

DEPENDENCIES
============
    python -m pip install numpy scipy matplotlib nibabel tifffile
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
    import nibabel as nib
    import numpy as np
    import tifffile
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.stats import pearsonr
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install with:\n"
        "  python -m pip install numpy scipy matplotlib nibabel tifffile\n"
        f"Original error: {exc}"
    ) from exc


SCRIPT_VERSION = "1.0.0"
EPS = 1e-12
RANDOM_SEED = 20260920
FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


@dataclass(frozen=True)
class Convention:
    """Mapping from the supplied GT NIfTI to registration physical XYZ."""

    name: str
    spatial_flips_xyz: tuple[bool, bool, bool]
    component_signs_xyz: tuple[float, float, float]


CONVENTIONS = {
    # Convention previously resolved with Ed for the supplied synthetic data.
    "ed": Convention("ed", (True, False, True), (-1.0, 1.0, -1.0)),
    # Use only if both files already use the same orientation and vector signs.
    "identity": Convention("identity", (False, False, False), (1.0, 1.0, 1.0)),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute matched GT and estimated Jacobians after equal physical "
            "smoothing of both displacement fields."
        )
    )
    parser.add_argument("results_dir", nargs="?", type=Path)
    parser.add_argument("gt_displacement", nargs="?", type=Path)
    parser.add_argument("gt_magnitude", nargs="?", type=Path)
    parser.add_argument("gt_jacobian", nargs="?", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--scales-um",
        type=float,
        nargs="+",
        default=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        help="Gaussian sigma values in micrometres. Default: 0 2 4 6 8 10 12",
    )
    parser.add_argument(
        "--moving-threshold-um",
        type=float,
        default=0.25,
        help="GT magnitude defining the moving region. Default: 0.25",
    )
    parser.add_argument(
        "--convention",
        choices=tuple(CONVENTIONS),
        default="ed",
        help="Ground-truth coordinate convention. Default: ed",
    )
    parser.add_argument(
        "--gt-vector-axis",
        default="auto",
        help="Axis containing the three GT components. Default: auto",
    )
    parser.add_argument(
        "--near-best-rmse-percent",
        type=float,
        default=5.0,
        help=(
            "Recommended scale must be within this percentage of the best "
            "moving-region RMSE. Default: 5"
        ),
    )
    parser.add_argument(
        "--near-best-rmse-absolute",
        type=float,
        default=0.01,
        help=(
            "Absolute Jacobian-RMSE tolerance around the minimum. The larger "
            "of this and the percentage tolerance is used. Default: 0.01"
        ),
    )
    parser.add_argument(
        "--near-best-ccc",
        type=float,
        default=0.05,
        help=(
            "Recommended scale must be within this absolute CCC difference "
            "of the best CCC. Default: 0.05"
        ),
    )
    parser.add_argument(
        "--stability-relative-rmse",
        type=float,
        default=0.10,
        help=(
            "Adjacent scales are called stable when relative RMSE change is "
            "at most this value. Default: 0.10"
        ),
    )
    parser.add_argument(
        "--stability-absolute-rmse",
        type=float,
        default=0.01,
        help=(
            "Adjacent scales also count as RMSE-stable when their absolute "
            "RMSE change is at most this value. Default: 0.01"
        ),
    )
    parser.add_argument(
        "--stability-ccc-change",
        type=float,
        default=0.05,
        help=(
            "Adjacent scales are called stable when absolute CCC change is at "
            "most this value. Default: 0.05"
        ),
    )
    parser.add_argument(
        "--max-plot-points",
        type=int,
        default=200000,
        help="Maximum deterministic sample in parity plots. Default: 200000",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if any(scale < 0 for scale in args.scales_um):
        parser.error("--scales-um values must be non-negative")
    args.scales_um = sorted(set(float(value) for value in args.scales_um))
    if 0.0 not in args.scales_um:
        args.scales_um.insert(0, 0.0)
    if args.moving_threshold_um < 0:
        parser.error("--moving-threshold-um must be non-negative")
    if args.near_best_rmse_percent < 0:
        parser.error("--near-best-rmse-percent must be non-negative")
    if args.near_best_rmse_absolute < 0:
        parser.error("--near-best-rmse-absolute must be non-negative")
    if args.near_best_ccc < 0:
        parser.error("--near-best-ccc must be non-negative")
    return args


def select_paths(args: argparse.Namespace) -> argparse.Namespace:
    """Use command-line paths when supplied; otherwise show four dialogs."""
    required = (
        args.results_dir,
        args.gt_displacement,
        args.gt_magnitude,
        args.gt_jacobian,
    )
    if all(value is not None for value in required):
        if args.output_dir is None:
            args.output_dir = args.results_dir / "Jacobian_physical_smoothing_sweep"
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
    types = [("NIfTI", "*.nii *.nii.gz"), ("All files", "*.*")]
    if args.gt_displacement is None:
        value = filedialog.askopenfilename(
            title="2 of 4: Select GT DISPLACEMENT NIfTI", filetypes=types
        )
        args.gt_displacement = Path(value) if value else None
    if args.gt_magnitude is None:
        value = filedialog.askopenfilename(
            title="3 of 4: Select GT MAGNITUDE NIfTI", filetypes=types
        )
        args.gt_magnitude = Path(value) if value else None
    if args.gt_jacobian is None:
        value = filedialog.askopenfilename(
            title="4 of 4: Select GT JACOBIAN NIfTI", filetypes=types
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
        args.output_dir = args.results_dir / "Jacobian_physical_smoothing_sweep"
    return args


def require_file(folder: Path, name: str) -> Path:
    path = folder / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    return path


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


def load_estimated_full_field(results_dir: Path, summary: dict) -> tuple[dict, str]:
    """Load the full transform, not version-2 residual non-rigid output."""
    combined = {
        "dx": "combined_displacement_dx_um.tif",
        "dy": "combined_displacement_dy_um.tif",
        "dz": "combined_displacement_dz_um.tif",
    }
    combined_available = all((results_dir / value).is_file() for value in combined.values())
    version = int(summary.get("output_convention_version", 1))
    primary = str(summary.get("primary_displacement_component", ""))

    if version >= 2 and primary == "residual_nonrigid_after_rigid_correction":
        if not combined_available:
            raise FileNotFoundError(
                "Version-2 result detected, but combined displacement files are "
                "missing. Ordinary displacement files contain only residual "
                "non-rigid motion and are not comparable with full synthetic GT."
            )
        names = combined
        source = "combined rigid + non-rigid displacement"
    elif combined_available:
        names = combined
        source = "combined rigid + non-rigid displacement"
    else:
        names = {
            "dx": "displacement_dx_um.tif",
            "dy": "displacement_dy_um.tif",
            "dz": "displacement_dz_um.tif",
        }
        source = "legacy full displacement"

    field = {
        component: read_tiff(require_file(results_dir, filename))
        for component, filename in names.items()
    }
    shape = field["dx"].shape
    if any(value.shape != shape for value in field.values()):
        raise ValueError("Estimated displacement component shapes differ")
    return field, source


def detect_vector_axis(shape: tuple[int, ...], requested: str) -> int:
    if requested != "auto":
        axis = int(requested)
        if axis < 0:
            axis += len(shape)
        if not 0 <= axis < len(shape) or shape[axis] != 3:
            raise ValueError(f"Vector axis {requested} is invalid for GT shape {shape}")
        return axis
    if shape[-1] == 3:
        return len(shape) - 1
    if shape[0] == 3:
        return 0
    candidates = [axis for axis, length in enumerate(shape) if length == 3]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        f"Cannot identify vector axis in GT shape {shape}. "
        "Set --gt-vector-axis explicitly."
    )


def load_gt_vector(path: Path, requested_axis: str) -> tuple[np.ndarray, dict]:
    image = nib.load(str(path))
    data = np.asarray(image.dataobj, dtype=np.float32)
    while data.ndim > 4 and 1 in data.shape:
        data = np.squeeze(data)
    if data.ndim != 4:
        raise ValueError(f"{path.name}: expected 4-D vector NIfTI, found {data.shape}")
    axis = detect_vector_axis(data.shape, requested_axis)
    data = np.moveaxis(data, axis, -1)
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
        raise ValueError(f"{path.name}: expected 3-D scalar NIfTI, found {data.shape}")
    return data, {
        "path": str(path.resolve()),
        "original_shape": list(image.shape),
        "affine": np.asarray(image.affine).tolist(),
        "zooms": [float(value) for value in image.header.get_zooms()],
    }


def registration_grid(
    summary: dict, shape_zyx: tuple[int, int, int]
) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    spacing_xyz = np.asarray(summary.get("registration_grid_spacing_xyz_um", []), dtype=float)
    if spacing_xyz.shape != (3,) or np.any(spacing_xyz <= 0):
        raise ValueError("summary.json lacks valid registration_grid_spacing_xyz_um")
    nz, ny, nx = shape_zyx
    x = np.arange(nx, dtype=float) * spacing_xyz[0]
    y = np.arange(ny, dtype=float) * spacing_xyz[1]
    z = np.arange(nz, dtype=float) * spacing_xyz[2]
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    return (xx, yy, zz), spacing_xyz


def input_extent_xyz(summary: dict) -> np.ndarray:
    shape_zyx = np.asarray(summary.get("input_shape_zyx", []), dtype=float)
    spacing_zyx = np.asarray(summary.get("input_spacing_zyx_um", []), dtype=float)
    if shape_zyx.shape != (3,) or spacing_zyx.shape != (3,):
        raise ValueError("summary.json lacks input_shape_zyx or input_spacing_zyx_um")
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
) -> tuple[dict, np.ndarray]:
    shapes = {
        tuple(gt_vector_xyzc.shape[:3]),
        tuple(gt_magnitude_xyz.shape),
        tuple(gt_jacobian_xyz.shape),
    }
    if len(shapes) != 1:
        raise ValueError(f"GT spatial shapes differ: {sorted(shapes)}")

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
    magnitude = np.sqrt(dx**2 + dy**2 + dz**2).astype(np.float32)
    return {
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "magnitude": magnitude,
        "supplied_magnitude": sample_scalar(gt_magnitude_xyz, coordinates),
        "supplied_jacobian": sample_scalar(gt_jacobian_xyz, coordinates),
    }, spacing_xyz


def normalized_gaussian(array: np.ndarray, sigma_zyx: tuple[float, ...]) -> np.ndarray:
    """Gaussian smoothing that does not spread NaNs into valid voxels."""
    finite = np.isfinite(array)
    if np.all(finite):
        return gaussian_filter(array, sigma=sigma_zyx, mode="nearest").astype(np.float32)
    values = np.where(finite, array, 0.0)
    weights = finite.astype(np.float32)
    smooth_values = gaussian_filter(values, sigma=sigma_zyx, mode="nearest")
    smooth_weights = gaussian_filter(weights, sigma=sigma_zyx, mode="nearest")
    output = np.full(array.shape, np.nan, dtype=np.float32)
    valid = smooth_weights > 1e-6
    output[valid] = smooth_values[valid] / smooth_weights[valid]
    return output


def smooth_field(field: dict, sigma_um: float, spacing_xyz: np.ndarray) -> dict:
    """Smooth all physical vector components by equal physical sigma."""
    if sigma_um <= 0:
        return {name: np.asarray(field[name], dtype=np.float32).copy() for name in ("dx", "dy", "dz")}
    sx, sy, sz = (float(value) for value in spacing_xyz)
    sigma_zyx = (sigma_um / sz, sigma_um / sy, sigma_um / sx)
    return {
        name: normalized_gaussian(np.asarray(field[name], dtype=np.float32), sigma_zyx)
        for name in ("dx", "dy", "dz")
    }


def jacobian_from_field(field: dict, spacing_xyz: np.ndarray) -> np.ndarray:
    """Compute det(I + grad(u)) for XYZ vectors stored in ZYX arrays."""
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

    f00, f01, f02 = 1.0 + dux_dx, dux_dy, dux_dz
    f10, f11, f12 = duy_dx, 1.0 + duy_dy, duy_dz
    f20, f21, f22 = duz_dx, duz_dy, 1.0 + duz_dz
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
            low = [slice(None)] * 3
            high = [slice(None)] * 3
            low[axis] = 0
            high[axis] = -1
            mask[tuple(low)] = False
            mask[tuple(high)] = False
    return mask


def lin_ccc(reference: np.ndarray, estimate: np.ndarray) -> float:
    reference_mean = float(np.mean(reference))
    estimate_mean = float(np.mean(estimate))
    reference_variance = float(np.var(reference))
    estimate_variance = float(np.var(estimate))
    covariance = float(
        np.mean((reference - reference_mean) * (estimate - estimate_mean))
    )
    denominator = (
        reference_variance
        + estimate_variance
        + (reference_mean - estimate_mean) ** 2
    )
    return 2.0 * covariance / denominator if denominator > EPS else np.nan


def scalar_metrics(
    scale_um: float,
    region: str,
    gt_jacobian: np.ndarray,
    estimated_jacobian: np.ndarray,
    mask: np.ndarray,
) -> dict:
    valid = mask & np.isfinite(gt_jacobian) & np.isfinite(estimated_jacobian)
    gt = gt_jacobian[valid].astype(float)
    estimate = estimated_jacobian[valid].astype(float)
    row = {
        "smoothing_sigma_um": float(scale_um),
        "smoothing_fwhm_um": float(scale_um * FWHM_PER_SIGMA),
        "region": region,
        "n": int(gt.size),
    }
    if not gt.size:
        return row
    error = estimate - gt
    row.update(
        {
            "gt_mean_J": float(np.mean(gt)),
            "gt_sd_J": float(np.std(gt, ddof=1)) if gt.size > 1 else np.nan,
            "gt_median_J": float(np.median(gt)),
            "estimated_mean_J": float(np.mean(estimate)),
            "estimated_sd_J": float(np.std(estimate, ddof=1)) if gt.size > 1 else np.nan,
            "estimated_median_J": float(np.median(estimate)),
            "bias_estimated_minus_GT": float(np.mean(error)),
            "error_sd": float(np.std(error, ddof=1)) if gt.size > 1 else np.nan,
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "p95_absolute_error": float(np.percentile(np.abs(error), 95)),
            "pearson_r": (
                float(pearsonr(gt, estimate).statistic)
                if gt.size >= 3 and np.std(gt) > EPS and np.std(estimate) > EPS
                else np.nan
            ),
            "lin_ccc": float(lin_ccc(gt, estimate)),
            "gt_expansion_fraction_J_gt_1p05": float(np.mean(gt > 1.05)),
            "estimated_expansion_fraction_J_gt_1p05": float(np.mean(estimate > 1.05)),
            "gt_compression_fraction_J_lt_0p95": float(np.mean(gt < 0.95)),
            "estimated_compression_fraction_J_lt_0p95": float(np.mean(estimate < 0.95)),
            "gt_nonpositive_fraction": float(np.mean(gt <= 0.0)),
            "estimated_nonpositive_fraction": float(np.mean(estimate <= 0.0)),
        }
    )
    return row


def select_recommended_scale(
    moving_rows: list[dict],
    near_rmse_percent: float,
    near_rmse_absolute: float,
    near_ccc: float,
) -> tuple[float, float, float, str]:
    """Return analysis scale, best RMSE/CCC scales, and validation status.

    A validated recommendation must be positive, near the best RMSE and CCC,
    and stable to the next tested scale. This avoids selecting the largest tested
    blur merely because accuracy is still improving there. If no scale meets all
    conditions, the function returns the minimum-RMSE scale for visualization
    but marks it as provisional rather than stable.
    """
    valid = [
        row
        for row in moving_rows
        if np.isfinite(row.get("rmse", np.nan)) and np.isfinite(row.get("lin_ccc", np.nan))
    ]
    if not valid:
        raise ValueError("No valid moving-region Jacobian metrics were produced")
    best_rmse_row = min(valid, key=lambda row: row["rmse"])
    best_ccc_row = max(valid, key=lambda row: row["lin_ccc"])
    rmse_tolerance = max(
        best_rmse_row["rmse"] * near_rmse_percent / 100.0,
        near_rmse_absolute,
    )
    rmse_limit = best_rmse_row["rmse"] + rmse_tolerance
    ccc_limit = best_ccc_row["lin_ccc"] - near_ccc
    candidates = [
        row
        for row in valid
        if row["smoothing_sigma_um"] > 0
        and row["rmse"] <= rmse_limit
        and row["lin_ccc"] >= ccc_limit
        and bool(row.get("stable_to_next_scale", False))
    ]
    if candidates:
        recommended = min(candidates, key=lambda row: row["smoothing_sigma_um"])
        status = "stable_regional_scale_found"
    else:
        recommended = best_rmse_row
        status = "no_stable_scale_in_tested_range"
    return (
        float(recommended["smoothing_sigma_um"]),
        float(best_rmse_row["smoothing_sigma_um"]),
        float(best_ccc_row["smoothing_sigma_um"]),
        status,
    )


def add_adjacent_stability(
    moving_rows: list[dict],
    relative_rmse_limit: float,
    absolute_rmse_limit: float,
    ccc_change_limit: float,
) -> None:
    rows = sorted(moving_rows, key=lambda row: row["smoothing_sigma_um"])
    for index, row in enumerate(rows):
        row["next_scale_sigma_um"] = np.nan
        row["relative_RMSE_change_to_next_scale"] = np.nan
        row["absolute_RMSE_change_to_next_scale"] = np.nan
        row["absolute_CCC_change_to_next_scale"] = np.nan
        row["stable_to_next_scale"] = False
        if index + 1 >= len(rows):
            continue
        following = rows[index + 1]
        current_rmse = float(row.get("rmse", np.nan))
        following_rmse = float(following.get("rmse", np.nan))
        current_ccc = float(row.get("lin_ccc", np.nan))
        following_ccc = float(following.get("lin_ccc", np.nan))
        if not all(np.isfinite(value) for value in (current_rmse, following_rmse, current_ccc, following_ccc)):
            continue
        relative_change = abs(following_rmse - current_rmse) / max(abs(current_rmse), EPS)
        ccc_change = abs(following_ccc - current_ccc)
        absolute_change = abs(following_rmse - current_rmse)
        row["next_scale_sigma_um"] = float(following["smoothing_sigma_um"])
        row["relative_RMSE_change_to_next_scale"] = float(relative_change)
        row["absolute_RMSE_change_to_next_scale"] = float(absolute_change)
        row["absolute_CCC_change_to_next_scale"] = float(ccc_change)
        row["stable_to_next_scale"] = bool(
            (relative_change <= relative_rmse_limit or absolute_change <= absolute_rmse_limit)
            and ccc_change <= ccc_change_limit
        )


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


def representative_z(mask: np.ndarray, gt_jacobian: np.ndarray) -> int:
    score = np.zeros(mask.shape[0], dtype=float)
    for z in range(mask.shape[0]):
        values = gt_jacobian[z][mask[z] & np.isfinite(gt_jacobian[z])]
        if values.size:
            score[z] = values.size * float(np.std(values))
    return int(np.argmax(score)) if np.any(score > 0) else mask.shape[0] // 2


def robust_limit(values: np.ndarray, percentile: float, minimum: float) -> float:
    finite = values[np.isfinite(values)]
    return max(float(np.percentile(np.abs(finite), percentile)) if finite.size else minimum, minimum)


def plot_accuracy_vs_scale(
    path: Path,
    moving_rows: list[dict],
    recommended_scale: float,
    recommendation_status: str,
) -> None:
    rows = sorted(moving_rows, key=lambda row: row["smoothing_sigma_um"])
    scales = np.asarray([row["smoothing_sigma_um"] for row in rows], dtype=float)
    rmse = np.asarray([row.get("rmse", np.nan) for row in rows], dtype=float)
    ccc = np.asarray([row.get("lin_ccc", np.nan) for row in rows], dtype=float)
    bias = np.asarray([row.get("bias_estimated_minus_GT", np.nan) for row in rows], dtype=float)
    p95 = np.asarray([row.get("p95_absolute_error", np.nan) for row in rows], dtype=float)
    expansion_error = np.asarray(
        [
            row.get("estimated_expansion_fraction_J_gt_1p05", np.nan)
            - row.get("gt_expansion_fraction_J_gt_1p05", np.nan)
            for row in rows
        ],
        dtype=float,
    )
    compression_error = np.asarray(
        [
            row.get("estimated_compression_fraction_J_lt_0p95", np.nan)
            - row.get("gt_compression_fraction_J_lt_0p95", np.nan)
            for row in rows
        ],
        dtype=float,
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    panels = [
        (rmse, "Jacobian RMSE", "RMSE", "#d1495b"),
        (ccc, "Lin's concordance", "CCC", "#2a9d8f"),
        (bias, "Mean error", "Estimated J minus GT J", "#457b9d"),
    ]
    for ax, (values, title, ylabel, colour) in zip(axes.ravel()[:3], panels):
        ax.plot(scales, values, marker="o", linewidth=2.2, color=colour)
        ax.axvline(recommended_scale, color="black", linestyle="--", linewidth=1.2)
        ax.axhline(0, color="0.4", linewidth=0.8) if title == "Mean error" else None
        ax.set_title(title)
        ax.set_xlabel("Gaussian smoothing sigma (µm)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    ax = axes.ravel()[3]
    ax.plot(scales, p95, marker="o", label="P95 |J error|", color="#6a4c93")
    ax.plot(scales, np.abs(expansion_error), marker="s", label="|expansion burden error|", color="#e76f51")
    ax.plot(scales, np.abs(compression_error), marker="^", label="|compression burden error|", color="#264653")
    ax.axvline(recommended_scale, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("Tail and burden errors")
    ax.set_xlabel("Gaussian smoothing sigma (µm)")
    ax.set_ylabel("Absolute error")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    label = (
        "stable regional scale"
        if recommendation_status == "stable_regional_scale_found"
        else "provisional minimum-RMSE scale; no plateau found"
    )
    fig.suptitle(
        "Matched physical smoothing of GT and estimated displacement\n"
        f"Dashed line: {label}, σ = {recommended_scale:g} µm",
        fontsize=16,
    )
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_maps_across_scales(
    path: Path,
    scales: list[float],
    jacobians: dict[float, tuple[np.ndarray, np.ndarray]],
    mask: np.ndarray,
    z: int,
) -> None:
    figure_scales = scales[:6]
    fig, axes = plt.subplots(
        len(figure_scales), 3, figsize=(12, 3.35 * len(figure_scales)), squeeze=False,
        constrained_layout=True,
    )
    all_values = []
    all_errors = []
    for scale in figure_scales:
        gt_j, est_j = jacobians[scale]
        all_values.extend((gt_j[mask], est_j[mask]))
        all_errors.append((est_j - gt_j)[mask])
    deviation = robust_limit(np.concatenate(all_values) - 1.0, 99, 0.05)
    error_limit = robust_limit(np.concatenate(all_errors), 99, 0.03)

    for row_index, scale in enumerate(figure_scales):
        gt_j, est_j = jacobians[scale]
        error = est_j - gt_j
        panels = (
            (gt_j[z], "GT Jacobian", 1 - deviation, 1 + deviation),
            (est_j[z], "Estimated Jacobian", 1 - deviation, 1 + deviation),
            (error[z], "Estimated minus GT", -error_limit, error_limit),
        )
        for column, (image, title, low, high) in enumerate(panels):
            ax = axes[row_index, column]
            shown = np.where(mask[z], image, np.nan)
            artist = ax.imshow(shown, origin="lower", cmap="RdBu_r", vmin=low, vmax=high)
            if row_index == 0:
                ax.set_title(title)
            if column == 0:
                ax.set_ylabel(f"σ={scale:g} µm\nY index")
            ax.set_xlabel("X index")
            fig.colorbar(artist, ax=ax, shrink=0.72)
    fig.suptitle(f"Jacobian scale space, representative Z index {z}", fontsize=16)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_recommended_validation(
    path: Path,
    gt_j: np.ndarray,
    est_j: np.ndarray,
    mask: np.ndarray,
    scale_um: float,
    max_points: int,
) -> None:
    valid = mask & np.isfinite(gt_j) & np.isfinite(est_j)
    flat_indices = np.flatnonzero(valid)
    rng = np.random.default_rng(RANDOM_SEED)
    if max_points > 0 and flat_indices.size > max_points:
        flat_indices = rng.choice(flat_indices, max_points, replace=False)
    gt = gt_j.ravel()[flat_indices].astype(float)
    estimate = est_j.ravel()[flat_indices].astype(float)
    error = estimate - gt
    mean = 0.5 * (estimate + gt)
    bias = float(np.mean(error))
    error_sd = float(np.std(error, ddof=1)) if error.size > 1 else np.nan
    rmse = float(np.sqrt(np.mean(error**2)))
    ccc = float(lin_ccc(gt, estimate))
    correlation = (
        float(pearsonr(gt, estimate).statistic)
        if gt.size >= 3 and np.std(gt) > EPS and np.std(estimate) > EPS
        else np.nan
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    artist = axes[0].hexbin(gt, estimate, gridsize=55, bins="log", mincnt=1, cmap="viridis")
    fig.colorbar(artist, ax=axes[0], label="count density")
    values = np.concatenate((gt, estimate))
    low, high = np.percentile(values, (0.5, 99.5))
    margin = 0.04 * max(high - low, 0.01)
    axes[0].plot((low - margin, high + margin), (low - margin, high + margin), "r--")
    axes[0].set_xlim(low - margin, high + margin)
    axes[0].set_ylim(low - margin, high + margin)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("GT Jacobian")
    axes[0].set_ylabel("Estimated Jacobian")
    axes[0].set_title("Parity")
    axes[0].text(
        0.04,
        0.96,
        f"RMSE={rmse:.4f}\nr={correlation:.3f}\nCCC={ccc:.3f}",
        transform=axes[0].transAxes,
        va="top",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"},
    )

    artist = axes[1].hexbin(mean, error, gridsize=55, bins="log", mincnt=1, cmap="magma")
    fig.colorbar(artist, ax=axes[1], label="count density")
    axes[1].axhline(bias, color="black", linewidth=1.4, label=f"bias {bias:.4f}")
    if np.isfinite(error_sd):
        axes[1].axhline(bias + 1.96 * error_sd, color="black", linestyle="--")
        axes[1].axhline(bias - 1.96 * error_sd, color="black", linestyle="--")
    axes[1].set_xlabel("Mean of GT and estimated J")
    axes[1].set_ylabel("Estimated J minus GT J")
    axes[1].set_title("Bland–Altman")
    axes[1].legend(frameon=False)

    fig.suptitle(
        f"Moving-region Jacobian at regional smoothing scale σ={scale_um:g} µm\n"
        f"Gaussian FWHM={scale_um * FWHM_PER_SIGMA:.2f} µm",
        fontsize=15,
    )
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def format_number(value: float, digits: int = 4) -> str:
    return "NA" if not np.isfinite(value) else f"{value:.{digits}f}"


def write_report(
    path: Path,
    moving_rows: list[dict],
    recommended_scale: float,
    best_rmse_scale: float,
    best_ccc_scale: float,
    field_source: str,
    recommendation_status: str,
    args: argparse.Namespace,
) -> None:
    lookup = {float(row["smoothing_sigma_um"]): row for row in moving_rows}
    recommended = lookup[recommended_scale]
    raw = lookup[0.0]
    stable = bool(recommended.get("stable_to_next_scale", False))
    next_scale = recommended.get("next_scale_sigma_um", np.nan)

    lines = [
        "JACOBIAN PHYSICAL-SMOOTHING SWEEP",
        "===================================",
        "",
        f"Script version: {SCRIPT_VERSION}",
        f"Estimated field: {field_source}",
        f"GT convention: {args.convention}",
        f"Moving region: GT magnitude >= {args.moving_threshold_um:g} um",
        "Smoothing definition: isotropic physical Gaussian sigma",
        f"Scales tested: {', '.join(f'{value:g}' for value in args.scales_um)} um",
        "",
        "MAIN RESULT",
        "-----------",
        f"Raw Jacobian RMSE: {format_number(float(raw.get('rmse', np.nan)))}",
        f"Raw Jacobian CCC: {format_number(float(raw.get('lin_ccc', np.nan)))}",
        f"Scale-selection status: {recommendation_status}",
        f"Selected analysis sigma: {recommended_scale:g} um",
        f"Selected Gaussian FWHM: {recommended_scale * FWHM_PER_SIGMA:.3f} um",
        f"Selected-scale RMSE: {format_number(float(recommended.get('rmse', np.nan)))}",
        f"Selected-scale CCC: {format_number(float(recommended.get('lin_ccc', np.nan)))}",
        f"Selected-scale bias: {format_number(float(recommended.get('bias_estimated_minus_GT', np.nan)))}",
        f"Minimum-RMSE scale: {best_rmse_scale:g} um",
        f"Maximum-CCC scale: {best_ccc_scale:g} um",
    ]
    if np.isfinite(float(next_scale)):
        lines.extend(
            [
                f"Stable from {recommended_scale:g} to {float(next_scale):g} um: {'YES' if stable else 'NO'}",
                (
                    "Relative RMSE change over this interval: "
                    f"{format_number(float(recommended.get('relative_RMSE_change_to_next_scale', np.nan)))}"
                ),
                (
                    "Absolute RMSE change over this interval: "
                    f"{format_number(float(recommended.get('absolute_RMSE_change_to_next_scale', np.nan)))}"
                ),
                (
                    "Absolute CCC change over this interval: "
                    f"{format_number(float(recommended.get('absolute_CCC_change_to_next_scale', np.nan)))}"
                ),
            ]
        )

    lines.extend(
        [
            "",
            "ALL MOVING-REGION RESULTS",
            "-------------------------",
            "sigma_um   RMSE      CCC       bias      P95_abs_error   stable_to_next",
        ]
    )
    for row in sorted(moving_rows, key=lambda item: item["smoothing_sigma_um"]):
        lines.append(
            f"{row['smoothing_sigma_um']:8g}   "
            f"{format_number(float(row.get('rmse', np.nan))):>8}   "
            f"{format_number(float(row.get('lin_ccc', np.nan))):>8}   "
            f"{format_number(float(row.get('bias_estimated_minus_GT', np.nan))):>8}   "
            f"{format_number(float(row.get('p95_absolute_error', np.nan))):>13}   "
            f"{str(bool(row.get('stable_to_next_scale', False))):>14}"
        )

    lines.extend(
        [
            "",
            "HOW THE RECOMMENDATION WAS CHOSEN",
            "---------------------------------",
            (
                f"A validated recommendation is the smallest positive scale within "
                f"the larger of {args.near_best_rmse_percent:g}% or "
                f"{args.near_best_rmse_absolute:g} absolute units of minimum RMSE, and within "
                f"{args.near_best_ccc:g} of maximum CCC that is also stable to "
                "the next tested scale. When no scale meets all conditions, the "
                "minimum-RMSE scale is shown only as a provisional analysis scale."
            ),
            "",
            "INTERPRETATION",
            "--------------",
            "The zero-micrometre result is the raw voxelwise Jacobian.",
            "A positive result describes volume change over a physical neighbourhood.",
            "An improved Dice score does not validate displacement derivatives.",
            "Use the regional Jacobian only if agreement improves and becomes stable across scales.",
            "If RMSE remains high or CCC remains low at all scales, do not report Jacobian as validated.",
            "Displacement and endpoint error remain the primary validation measurements.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = select_paths(parse_args())
    results_dir = args.results_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output folder is not empty: {output_dir}\n"
            "Choose another folder or add --overwrite."
        )

    with require_file(results_dir, "summary.json").open("r", encoding="utf-8") as handle:
        registration_summary = json.load(handle)
    estimate, field_source = load_estimated_full_field(results_dir, registration_summary)
    shape = estimate["dx"].shape
    support = read_tiff(require_file(results_dir, "vessel_support_mask.tif"), np.uint8) > 0
    if support.shape != shape:
        raise ValueError("Support mask and estimated field shapes differ")

    gt_vector, gt_vector_meta = load_gt_vector(args.gt_displacement, args.gt_vector_axis)
    gt_magnitude, gt_magnitude_meta = load_gt_scalar(args.gt_magnitude)
    gt_jacobian, gt_jacobian_meta = load_gt_scalar(args.gt_jacobian)
    convention = CONVENTIONS[args.convention]
    gt, spacing_xyz = sample_ground_truth(
        gt_vector,
        gt_magnitude,
        gt_jacobian,
        registration_summary,
        shape,
        convention,
    )

    finite_vectors = support.copy()
    for name in ("dx", "dy", "dz", "magnitude"):
        finite_vectors &= np.isfinite(gt[name])
    base_mask = finite_vectors & interior_mask(shape)
    moving_mask = base_mask & (gt["magnitude"] >= args.moving_threshold_um)
    stationary_mask = base_mask & (gt["magnitude"] < args.moving_threshold_um)
    if not np.any(moving_mask):
        raise ValueError("No moving GT points overlap the vessel support")

    jacobians: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    rows: list[dict] = []
    masks = {
        "supported": base_mask,
        "moving": moving_mask,
        "stationary": stationary_mask,
    }
    for scale_um in args.scales_um:
        print(f"Computing matched Jacobians at sigma={scale_um:g} um ...")
        smooth_gt = smooth_field(gt, scale_um, spacing_xyz)
        smooth_estimate = smooth_field(estimate, scale_um, spacing_xyz)
        gt_j = jacobian_from_field(smooth_gt, spacing_xyz)
        estimate_j = jacobian_from_field(smooth_estimate, spacing_xyz)
        jacobians[scale_um] = (gt_j, estimate_j)
        for region, region_mask in masks.items():
            rows.append(scalar_metrics(scale_um, region, gt_j, estimate_j, region_mask))

    moving_rows = [row for row in rows if row["region"] == "moving"]
    add_adjacent_stability(
        moving_rows,
        args.stability_relative_rmse,
        args.stability_absolute_rmse,
        args.stability_ccc_change,
    )
    # Copy the stability fields into the matching all-region CSV rows.
    stability_lookup = {
        row["smoothing_sigma_um"]: {
            key: row[key]
            for key in (
                "next_scale_sigma_um",
                "relative_RMSE_change_to_next_scale",
                "absolute_RMSE_change_to_next_scale",
                "absolute_CCC_change_to_next_scale",
                "stable_to_next_scale",
            )
        }
        for row in moving_rows
    }
    for row in rows:
        row.update(stability_lookup[row["smoothing_sigma_um"]])

    (
        recommended_scale,
        best_rmse_scale,
        best_ccc_scale,
        recommendation_status,
    ) = select_recommended_scale(
        moving_rows,
        args.near_best_rmse_percent,
        args.near_best_rmse_absolute,
        args.near_best_ccc,
    )
    for row in rows:
        row["recommended_scale"] = bool(
            math.isclose(row["smoothing_sigma_um"], recommended_scale)
        )

    write_csv(output_dir / "01_Jacobian_smoothing_sweep_metrics.csv", rows)
    plot_accuracy_vs_scale(
        output_dir / "02_Jacobian_accuracy_vs_scale.png",
        moving_rows,
        recommended_scale,
        recommendation_status,
    )
    raw_gt_j, _ = jacobians[0.0]
    z = representative_z(moving_mask, raw_gt_j)
    plot_maps_across_scales(
        output_dir / "03_Jacobian_maps_across_scales.png",
        args.scales_um,
        jacobians,
        moving_mask,
        z,
    )
    recommended_gt_j, recommended_estimate_j = jacobians[recommended_scale]
    plot_recommended_validation(
        output_dir / "04_recommended_scale_validation.png",
        recommended_gt_j,
        recommended_estimate_j,
        moving_mask,
        recommended_scale,
        args.max_plot_points,
    )

    write_tiff(output_dir / "selected_GT_Jacobian.tif", recommended_gt_j)
    write_tiff(output_dir / "selected_estimated_Jacobian.tif", recommended_estimate_j)
    write_tiff(
        output_dir / "selected_Jacobian_error_estimated_minus_GT.tif",
        recommended_estimate_j - recommended_gt_j,
    )
    write_tiff(output_dir / "moving_region_mask.tif", moving_mask.astype(np.uint8))

    write_report(
        output_dir / "Jacobian_smoothing_report.txt",
        moving_rows,
        recommended_scale,
        best_rmse_scale,
        best_ccc_scale,
        field_source,
        recommendation_status,
        args,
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
        "smoothing_definition": "isotropic physical Gaussian sigma",
        "scales_sigma_um": args.scales_um,
        "scales_fwhm_um": [value * FWHM_PER_SIGMA for value in args.scales_um],
        "moving_threshold_um": float(args.moving_threshold_um),
        "moving_points": int(np.sum(moving_mask)),
        "recommended_sigma_um": recommended_scale,
        "recommended_fwhm_um": recommended_scale * FWHM_PER_SIGMA,
        "recommendation_status": recommendation_status,
        "best_rmse_sigma_um": best_rmse_scale,
        "best_ccc_sigma_um": best_ccc_scale,
        "ground_truth_files": {
            "displacement": gt_vector_meta,
            "magnitude": gt_magnitude_meta,
            "jacobian": gt_jacobian_meta,
        },
        "registration_summary": registration_summary,
    }
    with (output_dir / "Jacobian_smoothing_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=True)

    row = next(
        item
        for item in moving_rows
        if math.isclose(item["smoothing_sigma_um"], recommended_scale)
    )
    raw = next(item for item in moving_rows if item["smoothing_sigma_um"] == 0.0)
    print("\nJacobian physical-smoothing sweep finished.")
    print(f"Results: {output_dir}")
    print(
        f"Raw: RMSE={raw.get('rmse', np.nan):.4g}, "
        f"CCC={raw.get('lin_ccc', np.nan):.4g}"
    )
    label = (
        "Stable regional sigma"
        if recommendation_status == "stable_regional_scale_found"
        else "Provisional minimum-RMSE sigma"
    )
    print(
        f"{label}={recommended_scale:g} um "
        f"(FWHM={recommended_scale * FWHM_PER_SIGMA:.3g} um): "
        f"RMSE={row.get('rmse', np.nan):.4g}, CCC={row.get('lin_ccc', np.nan):.4g}"
    )
    if recommendation_status != "stable_regional_scale_found":
        print(
            "No stable scale was established. Extend --scales-um beyond the "
            "current maximum before reporting a regional Jacobian."
        )
    print(
        "This scale selection is not automatic biological validation. "
        "Inspect the report and maps before reporting Jacobian results."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
