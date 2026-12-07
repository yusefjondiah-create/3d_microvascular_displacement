#!/usr/bin/env python3
"""
Distance-transform registration for longitudinal 3-D binary vessel images.

The baseline image is the fixed coordinate system. The target image is the
moving image. Registration has two conceptually different parts:

1. Rigid correction estimates session-to-session repositioning. It describes
   translation and rotation caused by mouse placement, microscope alignment,
   or stack location.
2. Diffeomorphic Demons estimates deformation after the rigid correction.
   This residual non-rigid field is the primary biological measurement.

The optimizer still follows the original workflow. Demons starts from the
rigid field and produces one combined transform. After registration, this
program separates the combined transform exactly as

    non_rigid = inverse(rigid) composed with combined

so that

    combined = rigid composed with non_rigid.

This separation preserves the original final registration while preventing
global repositioning from being reported as tissue displacement.

Primary output convention
-------------------------
The existing displacement filenames are retained for compatibility, but now
contain the residual NON-RIGID field:

    displacement_dx_um.tif
    displacement_dy_um.tif
    displacement_dz_um.tif
    displacement_magnitude_um.tif
    jacobian_determinant.tif
    local_volume_change_percent.tif
    log_jacobian.tif

Additional rigid-correction outputs use the prefix ``rigid_``. Additional
combined-transform outputs use the prefix ``combined_``. The registered target
mask and Dice-after score still use the full combined transform.

Interpret displacement and Jacobian only inside ``vessel_support_mask.tif``.

Examples
--------
GUI file selection, isotropic 1 um input:
    python distance_field_vessel_registration.py

Command line, anisotropic input whose NumPy axis order is Z,Y,X:
    python distance_field_vessel_registration.py baseline.tif target.tif \
        --output-dir registration_D1_D2 --spacing-zyx 1.0 0.3463 0.3463

Rigid-only negative control:
    python distance_field_vessel_registration.py baseline.tif target.tif \
        --output-dir rigid_only --mode rigid
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Iterable, Sequence

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import SimpleITK as sitk
    import tifffile
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install with:\n"
        "  python -m pip install numpy scipy matplotlib SimpleITK tifffile\n"
        f"Original error: {exc}"
    ) from exc


EPS = 1e-8
OUTPUT_CONVENTION_VERSION = 2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Register 3-D binary vessel TIFF stacks through signed distance maps."
    )
    p.add_argument("baseline", nargs="?", type=Path, help="Baseline TIFF stack")
    p.add_argument("target", nargs="?", type=Path, help="Target TIFF stack")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument(
        "--spacing-zyx",
        nargs=3,
        type=float,
        metavar=("Z", "Y", "X"),
        default=(1.0, 1.0, 1.0),
        help="Input voxel spacing in micrometres, in array order Z Y X",
    )
    p.add_argument(
        "--vessel-value",
        default="auto",
        help="Vessel label, or 'auto'. Auto maps label 1 to vessel for 1/2 masks.",
    )
    p.add_argument(
        "--mode",
        choices=("rigid", "deformable"),
        default="deformable",
        help=(
            "Rigid only, or rigid followed by diffeomorphic Demons. In deformable mode, "
            "the primary displacement outputs contain only the residual non-rigid field."
        ),
    )
    p.add_argument(
        "--registration-spacing-um",
        type=float,
        default=2,
        help="Isotropic working-grid spacing. Use 2 for more detail, 4 for a first test.",
    )
    p.add_argument(
        "--distance-clip-um",
        type=float,
        default=10.0,
        help="Clip signed distances to limit the influence of remote background",
    )
    p.add_argument(
        "--support-radius-um",
        type=float,
        default=10.0,
        help="Only summarize deformation within this distance of a baseline vessel",
    )
    p.add_argument(
        "--demons-iterations",
        nargs="+",
        type=int,
        default=(80, 150),
        help="Iterations from coarse to fine. Default: 60 100",
    )
    p.add_argument(
        "--demons-smoothing",
        type=float,
        default=1,
        help="Gaussian regularization in working-grid voxels",
    )
    p.add_argument(
        "--max-update-step-um",
        type=float,
        default=1.0,
        help="Maximum Demons update length per iteration",
    )
    p.add_argument(
        "--no-rigid",
        action="store_true",
        help=(
            "Skip rigid initialization. Intended only for controlled tests. The rigid field "
            "will then be zero and the non-rigid and combined fields will be identical."
        ),
    )
    p.add_argument(
    "--jacobian-smoothing-sigma-um",
    type=float,
    default=8,
    help="Physical Gaussian sigma for regional Jacobian maps in micrometres",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into a non-empty output folder",
    )
    return p.parse_args()


def choose_paths_with_gui() -> tuple[Path, Path, Path]:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise SystemExit("Supply baseline, target, and --output-dir on the command line.") from exc

    root = tk.Tk()
    root.withdraw()
    baseline = filedialog.askopenfilename(
        title="Choose BASELINE binary vessel TIFF",
        filetypes=[("TIFF", "*.tif *.tiff"), ("All files", "*.*")],
    )
    target = filedialog.askopenfilename(
        title="Choose TARGET binary vessel TIFF",
        filetypes=[("TIFF", "*.tif *.tiff"), ("All files", "*.*")],
    )
    output = filedialog.askdirectory(title="Choose an output folder")
    root.destroy()
    if not baseline or not target or not output:
        raise SystemExit("File selection was cancelled.")
    return Path(baseline), Path(target), Path(output)


def load_mask(path: Path, vessel_value: str) -> tuple[np.ndarray, dict]:
    arr = np.asarray(tifffile.imread(path))
    arr = np.squeeze(arr)
    if arr.ndim != 3:
        raise ValueError(f"{path.name}: expected a 3-D TIFF stack, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{path.name}: image contains NaN or infinite values")

    values, counts = np.unique(arr, return_counts=True)
    if vessel_value != "auto":
        try:
            vv = float(vessel_value)
        except ValueError as exc:
            raise ValueError("--vessel-value must be numeric or 'auto'") from exc
        mask = arr == vv
        selected = vv
    elif 1 in values and 2 in values and len(values) <= 3:
        mask = arr == 1
        selected = 1
    elif set(values.tolist()).issubset({0, 1}):
        mask = arr == 1
        selected = 1
    elif len(values) == 2 and 0 in values:
        selected = values[values != 0][0]
        mask = arr == selected
    elif len(values) == 2:
        selected = values[np.argmin(counts)]
        mask = arr == selected
    else:
        raise ValueError(
            f"{path.name}: cannot infer the vessel label from values {values[:20].tolist()}. "
            "Specify --vessel-value."
        )

    fraction = float(mask.mean())
    if mask.sum() == 0:
        raise ValueError(f"{path.name}: no vessel voxels were found")
    if fraction > 0.5:
        raise ValueError(
            f"{path.name}: inferred vessel fraction is {fraction:.1%}. "
            "This looks like background. Specify --vessel-value explicitly."
        )
    metadata = {
        "path": str(path.resolve()),
        "shape_zyx": [int(v) for v in arr.shape],
        "unique_values": [float(v) for v in values[:50]],
        "selected_vessel_value": float(selected),
        "vessel_fraction": fraction,
    }
    return mask.astype(np.uint8), metadata


def numpy_to_sitk(array_zyx: np.ndarray, spacing_zyx: Sequence[float]) -> sitk.Image:
    image = sitk.GetImageFromArray(array_zyx)
    image.SetSpacing(tuple(float(v) for v in spacing_zyx[::-1]))
    image.SetOrigin((0.0, 0.0, 0.0))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    return image


def resample_isotropic(
    image: sitk.Image,
    spacing_um: float,
    interpolator: int,
    output_pixel_type: int,
) -> sitk.Image:
    old_size = np.asarray(image.GetSize(), dtype=float)
    old_spacing = np.asarray(image.GetSpacing(), dtype=float)
    new_spacing = np.full(3, float(spacing_um), dtype=float)
    new_size = np.maximum(1, np.round((old_size - 1) * old_spacing / new_spacing).astype(int) + 1)
    return sitk.Resample(
        image,
        [int(v) for v in new_size],
        sitk.Transform(3, sitk.sitkIdentity),
        interpolator,
        image.GetOrigin(),
        tuple(new_spacing.tolist()),
        image.GetDirection(),
        0.0,
        output_pixel_type,
    )


def signed_distance(mask: sitk.Image, clip_um: float) -> sitk.Image:
    dist = sitk.SignedMaurerDistanceMap(
        sitk.Cast(mask > 0, sitk.sitkUInt8),
        insideIsPositive=False,
        squaredDistance=False,
        useImageSpacing=True,
    )
    dist = sitk.Clamp(dist, lowerBound=-float(clip_um), upperBound=float(clip_um))
    return sitk.Cast(dist / float(clip_um), sitk.sitkFloat32)


def vessel_support(mask: sitk.Image, radius_um: float) -> np.ndarray:
    """Return voxels inside or within radius_um of a baseline vessel."""
    raw_dist = sitk.SignedMaurerDistanceMap(
        sitk.Cast(mask > 0, sitk.sitkUInt8),
        insideIsPositive=False,
        squaredDistance=False,
        useImageSpacing=True,
    )
    return np.abs(sitk.GetArrayFromImage(raw_dist)) <= float(radius_um)


def rigid_registration(fixed: sitk.Image, moving: sitk.Image) -> sitk.Transform:
    initial = sitk.CenteredTransformInitializer(
        fixed,
        moving,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsCorrelation()
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.20, seed=20260918)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0,
        minStep=0.001,
        numberOfIterations=250,
        gradientMagnitudeTolerance=1e-6,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel((4, 2, 1))
    reg.SetSmoothingSigmasPerLevel((2.0, 1.0, 0.0))
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(initial, inPlace=False)
    out = reg.Execute(fixed, moving)
    print(
        f"Rigid registration: metric={reg.GetMetricValue():.6f}, "
        f"iterations={reg.GetOptimizerIteration()}, stop='{reg.GetOptimizerStopConditionDescription()}'"
    )
    return out


def transform_to_field(transform: sitk.Transform, reference: sitk.Image) -> sitk.Image:
    """Sample a physical transform as an XYZ displacement vector at each grid voxel."""
    f = sitk.TransformToDisplacementFieldFilter()
    f.SetReferenceImage(reference)
    f.SetOutputPixelType(sitk.sitkVectorFloat64)
    return f.Execute(transform)


def residual_nonrigid_field(
    combined_field: sitk.Image,
    rigid_transform: sitk.Transform,
    reference: sitk.Image,
) -> sitk.Image:
    """Remove rigid repositioning from a combined displacement field.

    SimpleITK registration transforms map a point in the fixed image to the
    corresponding sampling point in the moving image. Let C be the combined
    fixed-to-moving transform and R the rigid fixed-to-moving transform. The
    residual non-rigid transform N is

        N(x) = R^{-1}(C(x)).

    Therefore C(x) = R(N(x)). Pure rigid motion gives N(x) = x and a zero
    residual field. The returned vectors are expressed in the fixed-image
    physical X, Y, Z axes and measured in micrometres.

    A CompositeTransform applies the last transform first. Adding R^{-1}
    followed by C therefore evaluates R^{-1}(C(x)). The reconstruction check
    below protects this convention from an unnoticed ordering error.
    """
    combined_transform = sitk.DisplacementFieldTransform(sitk.Image(combined_field))
    inverse_rigid = rigid_transform.GetInverse()
    residual_transform = sitk.CompositeTransform(3)
    residual_transform.AddTransform(inverse_rigid)
    residual_transform.AddTransform(combined_transform)
    residual_field = transform_to_field(residual_transform, reference)

    # Verify C(x) = R(N(x)) at representative grid locations. The sampled
    # residual field is evaluated at exact grid points, so only floating-point
    # error is expected.
    residual_field_transform = sitk.DisplacementFieldTransform(sitk.Image(residual_field))
    size = reference.GetSize()
    test_indices = [
        (0, 0, 0),
        tuple(max(0, int(s // 2)) for s in size),
        tuple(max(0, int(s - 1)) for s in size),
    ]
    reconstruction_errors = []
    for index in test_indices:
        point = reference.TransformIndexToPhysicalPoint(index)
        expected = np.asarray(combined_transform.TransformPoint(point), dtype=float)
        residual_point = residual_field_transform.TransformPoint(point)
        reconstructed = np.asarray(rigid_transform.TransformPoint(residual_point), dtype=float)
        reconstruction_errors.append(float(np.linalg.norm(reconstructed - expected)))
    tolerance_um = max(1e-5, 1e-5 * max(reference.GetSpacing()))
    if max(reconstruction_errors) > tolerance_um:
        raise RuntimeError(
            "Rigid/non-rigid field separation failed its reconstruction check. "
            f"Maximum point error: {max(reconstruction_errors):.6g} um"
        )
    return residual_field


def displacement_arrays(field: sitk.Image) -> dict[str, np.ndarray]:
    """Return XYZ components and magnitude from a SimpleITK displacement field."""
    vector = sitk.GetArrayFromImage(field).astype(np.float32)  # Z,Y,X,vector XYZ
    return {
        "vector": vector,
        "dx": vector[..., 0],
        "dy": vector[..., 1],
        "dz": vector[..., 2],
        "magnitude": np.linalg.norm(vector, axis=-1).astype(np.float32),
    }


def _unwrap_single_transform(transform: sitk.Transform) -> sitk.Transform:
    """Unwrap one-element CompositeTransforms returned by ImageRegistrationMethod."""
    current = transform
    while current.GetName() == "CompositeTransform" and current.GetNumberOfTransforms() == 1:
        current = current.GetNthTransform(0)
    return current


def rigid_parameters(transform: sitk.Transform) -> dict:
    """Extract readable rigid translation, rotation, center, and matrix values."""
    base = _unwrap_single_transform(transform)
    try:
        euler = sitk.Euler3DTransform(base)
    except RuntimeError:
        # ``--no-rigid`` uses an identity Transform rather than Euler3D. Report
        # explicit zeros so batch tables keep a stable schema.
        if base.GetName() == "Transform" and len(base.GetParameters()) == 0:
            return {
                "rigid_transform_type": "Identity",
                "rigid_translation_x_um": 0.0,
                "rigid_translation_y_um": 0.0,
                "rigid_translation_z_um": 0.0,
                "rigid_translation_magnitude_um": 0.0,
                "rigid_rotation_x_deg": 0.0,
                "rigid_rotation_y_deg": 0.0,
                "rigid_rotation_z_deg": 0.0,
                "rigid_rotation_magnitude_deg": 0.0,
                "rigid_center_xyz_um": [0.0, 0.0, 0.0],
                "rigid_matrix_row_major": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            }
        raise
    translation = np.asarray(euler.GetTranslation(), dtype=float)
    angles_rad = np.asarray((euler.GetAngleX(), euler.GetAngleY(), euler.GetAngleZ()), dtype=float)
    angles_deg = np.degrees(angles_rad)
    return {
        "rigid_transform_type": euler.GetName(),
        "rigid_translation_x_um": float(translation[0]),
        "rigid_translation_y_um": float(translation[1]),
        "rigid_translation_z_um": float(translation[2]),
        "rigid_translation_magnitude_um": float(np.linalg.norm(translation)),
        "rigid_rotation_x_deg": float(angles_deg[0]),
        "rigid_rotation_y_deg": float(angles_deg[1]),
        "rigid_rotation_z_deg": float(angles_deg[2]),
        "rigid_rotation_magnitude_deg": float(np.linalg.norm(angles_deg)),
        "rigid_center_xyz_um": [float(v) for v in euler.GetCenter()],
        "rigid_matrix_row_major": [float(v) for v in euler.GetMatrix()],
    }


def shrink_reference(image: sitk.Image, factor: int) -> sitk.Image:
    if factor == 1:
        return image
    new_size = [max(1, int(math.ceil(s / factor))) for s in image.GetSize()]
    old_extent = [(s - 1) * sp for s, sp in zip(image.GetSize(), image.GetSpacing())]
    new_spacing = [
        extent / max(1, size - 1) if size > 1 else sp
        for extent, size, sp in zip(old_extent, new_size, image.GetSpacing())
    ]
    return sitk.Resample(
        image,
        new_size,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkLinear,
        image.GetOrigin(),
        new_spacing,
        image.GetDirection(),
        0.0,
        image.GetPixelID(),
    )


def resample_field_to_reference(field: sitk.Image, reference: sitk.Image) -> sitk.Image:
    return sitk.Resample(
        field,
        reference,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkLinear,
        0.0,
        sitk.sitkVectorFloat64,
    )


def diffeomorphic_registration(
    fixed: sitk.Image,
    moving: sitk.Image,
    initial_transform: sitk.Transform,
    iterations: Sequence[int],
    smoothing: float,
    max_update_step_um: float,
) -> sitk.Image:
    factors = [2 ** i for i in range(len(iterations) - 1, -1, -1)]
    field: sitk.Image | None = None
    for level, (factor, n_iter) in enumerate(zip(factors, iterations), start=1):
        fixed_level = shrink_reference(fixed, factor)
        moving_level = sitk.Resample(
            moving,
            fixed_level,
            sitk.Transform(3, sitk.sitkIdentity),
            sitk.sitkLinear,
            1.0,
            sitk.sitkFloat32,
        )
        if field is None:
            field = transform_to_field(initial_transform, fixed_level)
        else:
            field = resample_field_to_reference(field, fixed_level)

        demons = sitk.DiffeomorphicDemonsRegistrationFilter()
        demons.SetNumberOfIterations(int(n_iter))
        demons.SetStandardDeviations(float(smoothing))
        demons.SetUpdateFieldStandardDeviations(float(smoothing))
        demons.SetMaximumUpdateStepLength(float(max_update_step_um))
        field = demons.Execute(fixed_level, moving_level, field)
        print(
            f"Demons level {level}/{len(iterations)}, factor={factor}, "
            f"iterations={demons.GetElapsedIterations()}, RMS={demons.GetRMSChange():.6g}, "
            f"metric={demons.GetMetric():.6g}"
        )
    assert field is not None
    if field.GetSize() != fixed.GetSize():
        field = resample_field_to_reference(field, fixed)
    return field


def save_tiff(path: Path, array: np.ndarray, dtype=None) -> None:
    if dtype is not None:
        array = array.astype(dtype)
    tifffile.imwrite(path, array, photometric="minisblack", metadata={"axes": "ZYX"})


def dice(a: np.ndarray, b: np.ndarray) -> float:
    denom = int(a.sum()) + int(b.sum())
    return float(2 * np.logical_and(a, b).sum() / denom) if denom else 1.0


def finite_percentiles(values: np.ndarray, percentiles: Iterable[float]) -> list[float]:
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return [float("nan") for _ in percentiles]
    return [float(v) for v in np.percentile(values, list(percentiles))]


def masked_z_mean(volume: np.ndarray, support: np.ndarray) -> np.ndarray:
    values = np.where(support, volume, np.nan)
    valid = np.sum(np.isfinite(values), axis=0)
    summed = np.nansum(values, axis=0)
    return np.divide(summed, valid, out=np.full(summed.shape, np.nan), where=valid > 0)


def robust_limits(image: np.ndarray, symmetric: bool = False) -> tuple[float, float]:
    vals = image[np.isfinite(image)]
    if vals.size == 0:
        return (0.0, 1.0)
    lo, hi = np.percentile(vals, (2, 98))
    if symmetric:
        bound = max(abs(float(lo)), abs(float(hi)), EPS)
        return -bound, bound
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def overlap_rgb(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a2 = a.max(axis=0).astype(float)
    b2 = b.max(axis=0).astype(float)
    return np.stack((a2, b2, np.zeros_like(a2)), axis=-1)


def save_qc_figures(
    output_dir: Path,
    baseline: np.ndarray,
    target: np.ndarray,
    registered: np.ndarray,
    displacement: np.ndarray,
    volume_percent: np.ndarray,
    support: np.ndarray,
) -> None:
    fig, ax = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    ax[0, 0].imshow(baseline.max(axis=0), cmap="gray", origin="lower")
    ax[0, 0].set_title("Baseline vessel MIP")
    ax[0, 1].imshow(target.max(axis=0), cmap="gray", origin="lower")
    ax[0, 1].set_title("Target vessel MIP")
    ax[0, 2].imshow(registered.max(axis=0), cmap="gray", origin="lower")
    ax[0, 2].set_title("Final registered target MIP")
    ax[1, 0].imshow(overlap_rgb(baseline, target), origin="lower")
    ax[1, 0].set_title("Before: baseline red, target green")
    ax[1, 1].imshow(overlap_rgb(baseline, registered), origin="lower")
    ax[1, 1].set_title("After rigid + non-rigid registration")
    difference = registered.astype(np.int8) - baseline.astype(np.int8)
    im = ax[1, 2].imshow(difference.max(axis=0), cmap="coolwarm", vmin=-1, vmax=1, origin="lower")
    ax[1, 2].set_title("Final registered target minus baseline")
    fig.colorbar(im, ax=ax[1, 2], shrink=0.75)
    for a in ax.ravel():
        a.axis("off")
    fig.savefig(output_dir / "01_registration_QC.png", dpi=180)
    plt.close(fig)

    disp_map = masked_z_mean(displacement, support)
    volume_map = masked_z_mean(volume_percent, support)
    d_lo, d_hi = robust_limits(disp_map)
    v_lo, v_hi = robust_limits(volume_map, symmetric=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    im0 = ax[0].imshow(disp_map, cmap="magma", vmin=max(0.0, d_lo), vmax=d_hi, origin="lower")
    ax[0].set_title("Residual non-rigid displacement across supported Z (um)")
    fig.colorbar(im0, ax=ax[0], shrink=0.82, label="um")
    im1 = ax[1].imshow(volume_map, cmap="RdBu_r", vmin=v_lo, vmax=v_hi, origin="lower")
    ax[1].set_title("Mean local volume change across supported Z (%)")
    fig.colorbar(im1, ax=ax[1], shrink=0.82, label="100 x (J - 1)")
    for a in ax:
        a.set_xlabel("X voxel on registration grid")
        a.set_ylabel("Y voxel on registration grid")
    fig.savefig(output_dir / "02_deformation_heatmaps.png", dpi=180)
    plt.close(fig)


def save_rigid_qc_figure(
    output_dir: Path,
    baseline: np.ndarray,
    target: np.ndarray,
    rigid_registered: np.ndarray,
    rigid_displacement: np.ndarray,
    support: np.ndarray,
    parameters: dict,
) -> None:
    """Save a separate view of global session-to-session rigid correction."""
    rigid_map = masked_z_mean(rigid_displacement, support)
    d_lo, d_hi = robust_limits(rigid_map)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    ax[0, 0].imshow(baseline.max(axis=0), cmap="gray", origin="lower")
    ax[0, 0].set_title("Baseline vessel MIP")
    ax[0, 1].imshow(target.max(axis=0), cmap="gray", origin="lower")
    ax[0, 1].set_title("Target before rigid correction")
    ax[0, 2].imshow(rigid_registered.max(axis=0), cmap="gray", origin="lower")
    ax[0, 2].set_title("Target after rigid correction")
    ax[1, 0].imshow(overlap_rgb(baseline, target), origin="lower")
    ax[1, 0].set_title("Before: baseline red, target green")
    ax[1, 1].imshow(overlap_rgb(baseline, rigid_registered), origin="lower")
    ax[1, 1].set_title("After rigid correction")
    im = ax[1, 2].imshow(
        rigid_map,
        cmap="viridis",
        vmin=max(0.0, d_lo),
        vmax=d_hi,
        origin="lower",
    )
    ax[1, 2].set_title("Rigid correction magnitude across supported Z")
    fig.colorbar(im, ax=ax[1, 2], shrink=0.75, label="um")
    for a in ax.ravel():
        a.axis("off")
    translation = parameters["rigid_translation_magnitude_um"]
    rotation = parameters["rigid_rotation_magnitude_deg"]
    fig.suptitle(
        f"Rigid correction: translation {translation:.3f} um, rotation {rotation:.3f} degrees",
        fontsize=15,
    )
    fig.savefig(output_dir / "03_rigid_correction_QC.png", dpi=180)
    plt.close(fig)


def write_summary_csv(path: Path, summary: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("metric", "value"))
        for key, value in summary.items():
            if isinstance(value, (dict, list, tuple)):
                writer.writerow((key, json.dumps(value)))
            else:
                writer.writerow((key, value))


def main() -> int:
    args = parse_args()
    if args.baseline is None or args.target is None or args.output_dir is None:
        gui_baseline, gui_target, gui_output = choose_paths_with_gui()
        args.baseline = args.baseline or gui_baseline
        args.target = args.target or gui_target
        args.output_dir = args.output_dir or gui_output

    if any(v <= 0 for v in args.spacing_zyx):
        raise ValueError("All values in --spacing-zyx must be positive")
    if args.registration_spacing_um <= 0:
        raise ValueError("--registration-spacing-um must be positive")
    if args.distance_clip_um <= 0 or args.support_radius_um <= 0:
        raise ValueError("Distance clip and support radius must be positive")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = [p for p in output_dir.iterdir() if p.is_file()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Output folder is not empty: {output_dir}\n"
            "Choose another folder or add --overwrite."
        )

    baseline_np, baseline_meta = load_mask(args.baseline, args.vessel_value)
    target_np, target_meta = load_mask(args.target, args.vessel_value)
    if baseline_np.shape != target_np.shape:
        raise ValueError(
            f"Input shapes differ: baseline {baseline_np.shape}, target {target_np.shape}. "
            "This trial version expects equal array dimensions and spacing."
        )

    spacing_zyx = tuple(float(v) for v in args.spacing_zyx)
    baseline_img = numpy_to_sitk(baseline_np, spacing_zyx)
    target_img = numpy_to_sitk(target_np, spacing_zyx)
    work_baseline_mask = resample_isotropic(
        baseline_img, args.registration_spacing_um, sitk.sitkNearestNeighbor, sitk.sitkUInt8
    )
    work_target_mask = resample_isotropic(
        target_img, args.registration_spacing_um, sitk.sitkNearestNeighbor, sitk.sitkUInt8
    )
    baseline_dist = signed_distance(work_baseline_mask, args.distance_clip_um)
    target_dist = signed_distance(work_target_mask, args.distance_clip_um)

    if args.no_rigid:
        rigid = sitk.Transform(3, sitk.sitkIdentity)
    else:
        rigid = rigid_registration(baseline_dist, target_dist)

    # Rigid field: global session-to-session correction only. This field
    # describes mouse repositioning, microscope alignment, and stack location.
    rigid_field = transform_to_field(rigid, baseline_dist)

    if args.mode == "rigid":
        combined_field = rigid_field
    else:
        # Demons is initialized by the rigid transform, exactly as in the
        # original implementation. Its output is the full combined field.
        combined_field = diffeomorphic_registration(
            baseline_dist,
            target_dist,
            rigid,
            tuple(args.demons_iterations),
            args.demons_smoothing,
            args.max_update_step_um,
        )

    # Primary biological field: deformation remaining after removing rigid
    # repositioning. For a rigid-only run this field should be zero. With
    # --no-rigid it is identical to the combined field.
    nonrigid_field = residual_nonrigid_field(combined_field, rigid, baseline_dist)
    rigid_values = rigid_parameters(rigid)

    # The SimpleITK transform constructor takes ownership of its input image.
    # Pass copies so all three fields remain available for export and summary.
    combined_transform = sitk.DisplacementFieldTransform(sitk.Image(combined_field))
    registered_img = sitk.Resample(
        target_img,
        baseline_img,
        combined_transform,
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    registered_np = sitk.GetArrayFromImage(registered_img).astype(np.uint8)

    rigid_registered_img = sitk.Resample(
        target_img,
        baseline_img,
        rigid,
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    rigid_registered_np = sitk.GetArrayFromImage(rigid_registered_img).astype(np.uint8)

    nonrigid_arrays = displacement_arrays(nonrigid_field)
    rigid_arrays = displacement_arrays(rigid_field)
    combined_arrays = displacement_arrays(combined_field)

    # Jacobian and volume-change outputs use the residual non-rigid field. A
    # rigid transform has determinant 1 and should not be interpreted as local
    # tissue expansion or compression.

    raw_jacobian_img = sitk.DisplacementFieldJacobianDeterminant(nonrigid_field)

    smoothed_jacobian_img = sitk.SmoothingRecursiveGaussian(
        sitk.Cast(raw_jacobian_img, sitk.sitkFloat32),
        sigma=float(args.jacobian_smoothing_sigma_um),
)

    raw_jacobian = sitk.GetArrayFromImage(raw_jacobian_img).astype(np.float32)
    smoothed_jacobian = sitk.GetArrayFromImage(smoothed_jacobian_img).astype(np.float32)

    volume_percent = (100.0 * (smoothed_jacobian - 1.0)).astype(np.float32)
    log_jacobian = np.full(smoothed_jacobian.shape, np.nan, dtype=np.float32)
    positive_j = smoothed_jacobian > 0
    log_jacobian[positive_j] = np.log(smoothed_jacobian[positive_j])

    baseline_dist_um = (
        sitk.GetArrayFromImage(baseline_dist).astype(np.float32) * float(args.distance_clip_um)
    )
    target_dist_um = (
        sitk.GetArrayFromImage(target_dist).astype(np.float32) * float(args.distance_clip_um)
    )
    support = vessel_support(work_baseline_mask, args.support_radius_um)

    save_tiff(output_dir / "registered_target_mask.tif", registered_np, np.uint8)
    save_tiff(output_dir / "rigid_registered_target_mask.tif", rigid_registered_np, np.uint8)
    save_tiff(output_dir / "baseline_signed_distance_um.tif", baseline_dist_um, np.float32)
    save_tiff(output_dir / "target_signed_distance_um.tif", target_dist_um, np.float32)

    # Compatibility filenames. These now contain NON-RIGID RESIDUAL motion and
    # remain the primary inputs used by the batch analysis.
    save_tiff(output_dir / "displacement_dx_um.tif", nonrigid_arrays["dx"], np.float32)
    save_tiff(output_dir / "displacement_dy_um.tif", nonrigid_arrays["dy"], np.float32)
    save_tiff(output_dir / "displacement_dz_um.tif", nonrigid_arrays["dz"], np.float32)
    save_tiff(
        output_dir / "displacement_magnitude_um.tif",
        nonrigid_arrays["magnitude"],
        np.float32,
    )

    # Rigid correction outputs. Their magnitude varies across the field when a
    # rotation is present, because points farther from the rotation center move
    # farther even under one global rigid transform.
    save_tiff(output_dir / "rigid_displacement_dx_um.tif", rigid_arrays["dx"], np.float32)
    save_tiff(output_dir / "rigid_displacement_dy_um.tif", rigid_arrays["dy"], np.float32)
    save_tiff(output_dir / "rigid_displacement_dz_um.tif", rigid_arrays["dz"], np.float32)
    save_tiff(
        output_dir / "rigid_displacement_magnitude_um.tif",
        rigid_arrays["magnitude"],
        np.float32,
    )

    # Combined outputs reproduce the field used for the final registered mask.
    # They are retained for auditing, not for primary tissue-motion analysis.
    save_tiff(output_dir / "combined_displacement_dx_um.tif", combined_arrays["dx"], np.float32)
    save_tiff(output_dir / "combined_displacement_dy_um.tif", combined_arrays["dy"], np.float32)
    save_tiff(output_dir / "combined_displacement_dz_um.tif", combined_arrays["dz"], np.float32)
    save_tiff(
        output_dir / "combined_displacement_magnitude_um.tif",
        combined_arrays["magnitude"],
        np.float32,
    )
    save_tiff(output_dir / "jacobian_determinant.tif", smoothed_jacobian, np.float32)
    save_tiff(output_dir / "local_volume_change_percent.tif", volume_percent, np.float32)
    save_tiff(output_dir / "log_jacobian.tif", log_jacobian, np.float32)
    save_tiff(output_dir / "vessel_support_mask.tif", support, np.uint8)
    save_tiff(output_dir / "raw_jacobian_determinant.tif", raw_jacobian, np.float32)
    save_tiff(output_dir / "smoothed_jacobian_determinant.tif", smoothed_jacobian, np.float32)

    work_spacing = tuple(float(v) for v in nonrigid_field.GetSpacing())
    voxel_volume_um3 = float(np.prod(np.asarray(spacing_zyx)))
    baseline_vessel_volume = float(baseline_np.sum() * voxel_volume_um3)
    target_vessel_volume = float(target_np.sum() * voxel_volume_um3)
    supported_disp = nonrigid_arrays["magnitude"][support]
    supported_rigid_disp = rigid_arrays["magnitude"][support]
    supported_combined_disp = combined_arrays["magnitude"][support]
    supported_j = smoothed_jacobian[support]
    d50, d95 = finite_percentiles(supported_disp, (50, 95))
    rigid_d50, rigid_d95 = finite_percentiles(supported_rigid_disp, (50, 95))
    combined_d50, combined_d95 = finite_percentiles(supported_combined_disp, (50, 95))
    j25, j50, j75 = finite_percentiles(supported_j, (25, 50, 75))

    summary = {
        "baseline_file": str(args.baseline.resolve()),
        "target_file": str(args.target.resolve()),
        "output_convention_version": OUTPUT_CONVENTION_VERSION,
        "mode": args.mode,
        "rigid_enabled": not args.no_rigid,
        "nonrigid_stage_run": args.mode == "deformable",
        "primary_displacement_component": "residual_nonrigid_after_rigid_correction",
        "registered_mask_transform": "combined_rigid_plus_nonrigid",
        "input_shape_zyx": [int(v) for v in baseline_np.shape],
        "input_spacing_zyx_um": list(spacing_zyx),
        "registration_grid_shape_zyx": [
            int(v) for v in nonrigid_arrays["magnitude"].shape
        ],
        "registration_grid_spacing_xyz_um": list(work_spacing),
        "distance_clip_um": float(args.distance_clip_um),
        "support_radius_um": float(args.support_radius_um),
        "baseline_vessel_value": baseline_meta["selected_vessel_value"],
        "target_vessel_value": target_meta["selected_vessel_value"],
        "dice_before": dice(baseline_np, target_np),
        "dice_after_rigid": dice(baseline_np, rigid_registered_np),
        "dice_after": dice(baseline_np, registered_np),
        "baseline_vessel_volume_um3": baseline_vessel_volume,
        "target_vessel_volume_um3": target_vessel_volume,
        "segmented_vessel_volume_change_percent": float(
            100.0 * (target_vessel_volume / baseline_vessel_volume - 1.0)
        ),
        "supported_voxel_fraction": float(support.mean()),
        "median_displacement_um_supported": d50,
        "p95_displacement_um_supported": d95,
        "median_rigid_displacement_um_supported": rigid_d50,
        "p95_rigid_displacement_um_supported": rigid_d95,
        "median_combined_displacement_um_supported": combined_d50,
        "p95_combined_displacement_um_supported": combined_d95,
        "jacobian_q25_supported": j25,
        "jacobian_median_supported": j50,
        "jacobian_q75_supported": j75,
        "median_local_volume_change_percent_supported": float(100.0 * (j50 - 1.0)),
        "fraction_expansion_J_gt_1p05_supported": float(np.mean(supported_j > 1.05)),
        "fraction_compression_J_lt_0p95_supported": float(np.mean(supported_j < 0.95)),
        "fraction_nonpositive_jacobian_supported": float(np.mean(supported_j <= 0.0)),
        **rigid_values,
        "field_direction": "baseline coordinate -> corresponding target coordinate",
        "dx_dy_dz_axis_meaning": "physical X, Y, Z in micrometres",
        "interpretation": (
            "Primary displacement and Jacobian outputs describe residual non-rigid deformation "
            "after removing the rigid correction. J>1 indicates local expansion and J<1 indicates "
            "local compression. Interpret only inside the support mask."
        ),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=True)
    write_summary_csv(output_dir / "summary.csv", summary)
    sitk.WriteTransform(rigid, str(output_dir / "rigid_transform.tfm"))
    save_qc_figures(
        output_dir,
        baseline_np,
        target_np,
        registered_np,
        nonrigid_arrays["magnitude"],
        volume_percent,
        support,
    )
    save_rigid_qc_figure(
        output_dir,
        baseline_np,
        target_np,
        rigid_registered_np,
        rigid_arrays["magnitude"],
        support,
        rigid_values,
    )

    print("\nFinished.")
    print(f"Results: {output_dir}")
    print(
        "Dice before / after rigid / after combined: "
        f"{summary['dice_before']:.4f} / {summary['dice_after_rigid']:.4f} / "
        f"{summary['dice_after']:.4f}"
    )
    print(f"Supported median rigid correction: {rigid_d50:.4f} um")
    print(f"Supported median residual non-rigid displacement: {d50:.4f} um")
    print(f"Supported median combined displacement: {combined_d50:.4f} um")
    print(f"Supported median Jacobian: {j50:.6f}")
    if summary["fraction_nonpositive_jacobian_supported"] > 0:
        print(
            "QC warning: the field contains non-positive Jacobians. Reduce Demons update length "
            "or increase smoothing before biological interpretation."
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
