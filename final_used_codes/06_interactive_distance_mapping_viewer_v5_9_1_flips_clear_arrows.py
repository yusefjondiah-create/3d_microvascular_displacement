"""
INTERACTIVE DISTANCE-MAPPING 3D DEFORMATION VIEWER - VERSION 5.2
=================================================================

A Plotly-based interactive 3D viewer for the NEW distance-field longitudinal
registration pipeline.

This is the distance-mapping successor to interactive_3d_deformation_viewer_v4.
It does NOT use 07_interpolated_fields_3d.csv or skeleton/TPS interpolation.
Instead it reads the registration TIFF/NIfTI outputs directly.

INPUTS ARE SEPARATE
-------------------
1. One completed distance-field registration result folder.
2. Baseline/fixed segmented vessel volume.
3. Target segmented vessel volume.
4. Optional raw baseline TPM volume.
5. Full-resolution voxel spacing in Z,Y,X (um/voxel).
6. Registration grid step, e.g. 2.

GRID-AWARE BEHAVIOUR
--------------------
The registration grid is endpoint-inclusive. For a full segmentation shape of
303 x 355 x 355 and grid step = 2, the expected field shape is:

    floor(303/2)+1 x floor(355/2)+1 x floor(355/2)+1
    = 152 x 178 x 178

For an exactly divisible axis, the endpoint adds one node, e.g. 416 at grid 4
produces 105 field nodes.

The vessel mesh remains full resolution. The registration fields remain on the
native coarse grid. Surface colours are obtained by physical-space interpolation
from the coarse field onto the vessel mesh. Displacement values remain in um.
They are NEVER multiplied or divided by the grid step.

EXPECTED REGISTRATION OUTPUTS
-----------------------------
The script searches recursively for common variants of:

    displacement_dx_um.tif
    displacement_dy_um.tif
    displacement_dz_um.tif
    displacement_magnitude_um.tif
    jacobian_determinant.tif

It also recognises names containing residual / nonrigid / deformable.
Magnitude is computed from dx/dy/dz if no magnitude file exists.
A smoothed Jacobian is calculated in physical units if needed.

OUTPUTS
-------
<registration folder>/interactive_distance_mapping_v5_8/

    01_Anatomy_3D.html
    02_Displacement_Magnitude_3D.html
    03_Displacement_Direction_3D.html
    04_Jacobian_Raw_3D.html
    05_Jacobian_Smoothed_3D.html
    06_Deformation_Demo_3D.html
    07_Displacement_Comparison.html
    08_Jacobian_Comparison.html
    00_VIEWER_README.txt

VISUAL FEATURES
---------------
- Full-resolution 3D vessel surface.
- Vessel surface coloured by residual non-rigid displacement magnitude.
- 3D residual displacement cones.
- Raw Jacobian surface.
- Gaussian-smoothed Jacobian surface, default sigma = 10 um.
- Optional coarse deformation-field cloud.
- Baseline + target vessel overlays.
- Optional raw TPM point-cloud overlay.
- Physical X/Y/Z axes in um.
- True image-volume bounding box.
- Automatic ROI dimensions.
- 50 um physical scale bar by default.
- Camera preset buttons.
- Flip X / Y / Z display controls.
- Black / white background switch.
- Baseline and target vessel colour controls.
- Quantitative heatmap palette control.
- Interactive colour-scale minimum / maximum controls.
- Explicit show / hide controls for every Plotly layer.
- Independent layer opacity controls inside each HTML viewer.
- High-resolution Plotly PNG export.
- Keyboard camera shortcuts inside each generated HTML.
- Camera save/restore through browser local storage + JSON download.
- Auto-rotation in the browser.
- Synchronized cameras in comparison figures.
- Optional 360 degree MP4 rendering if Kaleido + imageio-ffmpeg are installed.

BROWSER KEYBOARD SHORTCUTS
--------------------------
1 = Oblique A
2 = Top / XY
3 = Front / XZ
4 = Side / YZ
5 = Oblique B
6 = Opposite oblique
7 = Low oblique
8 = High oblique
C = save camera in browser + download camera_state.json
V = restore saved camera
F = return to default oblique camera
R = start / stop rotation
S = export PNG through Plotly

INSTALL
-------
pip install numpy scipy tifffile scikit-image plotly

Optional:
pip install nibabel imageio imageio-ffmpeg kaleido
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import math
import re
import sys
import warnings
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
import tifffile
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

try:
    import nibabel as nib
except Exception:
    nib = None

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None


VERSION = "5.3-memory"

# -----------------------------------------------------------------------------
# VISUAL DEFAULTS
# -----------------------------------------------------------------------------

# Memory-aware defaults. The startup dialog lets you choose a profile.
MAX_FIELD_POINTS = 15_000
MAX_CONE_POINTS = 1_500
MAX_RAW_POINTS = 8_000
MESH_STEP = 2

RENDER_PROFILES = {
    "Safe (recommended)": dict(mesh_step=2, field_points=15_000, cone_points=1_500, raw_points=8_000),
    "Balanced": dict(mesh_step=2, field_points=30_000, cone_points=2_500, raw_points=15_000),
    "High detail": dict(mesh_step=1, field_points=60_000, cone_points=5_000, raw_points=30_000),
}

def configure_render_profile(name: str):
    global MAX_FIELD_POINTS, MAX_CONE_POINTS, MAX_RAW_POINTS, MESH_STEP
    cfg = RENDER_PROFILES.get(name, RENDER_PROFILES["Safe (recommended)"])
    MESH_STEP = int(cfg["mesh_step"])
    MAX_FIELD_POINTS = int(cfg["field_points"])
    MAX_CONE_POINTS = int(cfg["cone_points"])
    MAX_RAW_POINTS = int(cfg["raw_points"])
    print(
        f"Rendering profile: {name} | mesh step={MESH_STEP} | "
        f"field={MAX_FIELD_POINTS:,} | vectors={MAX_CONE_POINTS:,} | raw={MAX_RAW_POINTS:,}"
    )

FIELD_POINT_SIZE = 2.8
FIELD_POINT_OPACITY = 0.26
CONE_OPACITY = 0.62
RAW_POINT_SIZE = 1.5
RAW_POINT_OPACITY = 0.11
BASE_SURFACE_OPACITY = 0.95
TARGET_SURFACE_OPACITY = 0.30

FIGURE_WIDTH = 1180
FIGURE_HEIGHT = 930
SCREENSHOT_SCALE = 4

DISPLACEMENT_CLIP_PERCENTILE = 99.0
JACOBIAN_CLIP_PERCENTILE = 99.0
DEFAULT_JACOBIAN_SIGMA_UM = 10.0
DEFAULT_FIELD_SUPPORT_RADIUS_UM = 50.0
DEFAULT_SCALE_BAR_UM = 50.0

OPACITY_PRESETS = {
    "Dense": 0.85,
    "Medium": 0.52,
    "Transparent": 0.25,
    "Very transparent": 0.10,
}

CAMERAS = {
    "Oblique A": dict(eye=dict(x=1.45, y=1.45, z=1.15), up=dict(x=0, y=0, z=1)),
    "Top / XY": dict(eye=dict(x=0, y=0, z=2.35), up=dict(x=0, y=1, z=0)),
    "Front / XZ": dict(eye=dict(x=0, y=-2.35, z=0), up=dict(x=0, y=0, z=1)),
    "Side / YZ": dict(eye=dict(x=2.35, y=0, z=0), up=dict(x=0, y=0, z=1)),
    "Oblique B": dict(eye=dict(x=-1.45, y=1.45, z=1.15), up=dict(x=0, y=0, z=1)),
    "Opposite": dict(eye=dict(x=-1.45, y=-1.45, z=1.15), up=dict(x=0, y=0, z=1)),
    "Low oblique": dict(eye=dict(x=1.75, y=1.35, z=0.55), up=dict(x=0, y=0, z=1)),
    "High oblique": dict(eye=dict(x=1.15, y=1.15, z=1.85), up=dict(x=0, y=0, z=1)),
}


# -----------------------------------------------------------------------------
# PATH / AXIS HELPERS
# -----------------------------------------------------------------------------


def _infer_isotropic_spacing_from_filename(path: Optional[Path]) -> Optional[float]:
    if path is None:
        return None
    m = re.search(r"iso(\d+)p(\d+)", Path(path).name.lower())
    if not m:
        return None
    try:
        return float(f"{m.group(1)}.{m.group(2)}")
    except Exception:
        return None


def _read_tiff_axes_hint(path: Path) -> str:
    try:
        with tifffile.TiffFile(str(path)) as tf:
            axes = str(tf.series[0].axes).upper()
        if axes == "QYX":
            axes = "ZYX"
        if axes in {"ZYX", "XYZ", "YXZ", "YZX", "XZY", "ZXY"}:
            return axes
    except Exception:
        pass
    return "ZYX"


def reorder_to_zyx(arr: np.ndarray, axis_order: str) -> np.ndarray:
    arr = np.squeeze(np.asarray(arr))
    if arr.ndim == 4:
        small_axes = [i for i, n in enumerate(arr.shape) if n <= 4]
        if small_axes:
            arr = np.take(arr, 0, axis=small_axes[0])
            arr = np.squeeze(arr)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
        axis_order = "ZYX"
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D volume. Got shape {arr.shape}.")
    axis_order = axis_order.upper().strip()
    if sorted(axis_order) != ["X", "Y", "Z"]:
        raise ValueError(f"Invalid axis order {axis_order!r}.")
    order = [axis_order.index("Z"), axis_order.index("Y"), axis_order.index("X")]
    return np.transpose(arr, order)


def read_volume(path: Path, axis_order: str = "ZYX") -> np.ndarray:
    path = Path(path)
    low = path.name.lower()
    if low.endswith((".tif", ".tiff")):
        arr = tifffile.imread(str(path))
        return reorder_to_zyx(arr, axis_order)
    if low.endswith((".nii", ".nii.gz")):
        if nib is None:
            raise RuntimeError("NIfTI input needs nibabel: pip install nibabel")
        arr = np.asarray(nib.load(str(path)).get_fdata())
        # NIfTI is conventionally XYZ in array order.
        return reorder_to_zyx(arr, "XYZ")
    if low.endswith(".npy"):
        return reorder_to_zyx(np.load(path), axis_order)
    if low.endswith(".npz"):
        z = np.load(path)
        keys = list(z.keys())
        if not keys:
            raise ValueError(f"No arrays found in {path}")
        return reorder_to_zyx(z[keys[0]], axis_order)
    raise ValueError(f"Unsupported volume format: {path}")


def segmentation_to_mask(arr: np.ndarray, vessel_label: int = 1) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == bool:
        return arr
    values = np.unique(arr)
    if vessel_label in values:
        return arr == vessel_label
    if set(values.tolist()).issubset({0, 1}):
        return arr.astype(bool)
    raise ValueError(
        f"Cannot identify vessel voxels. Vessel label={vessel_label}; "
        f"first labels={values[:20].tolist()}"
    )


# -----------------------------------------------------------------------------
# STARTUP DIALOG
# -----------------------------------------------------------------------------


def open_start_dialog(cli_folder: Optional[str] = None):
    """One startup form with independent paths and physical-grid settings."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except Exception as exc:
        raise SystemExit(f"Tkinter is required for the startup dialog: {exc}")

    root = tk.Tk()
    root.title("Distance-Mapping 3D Viewer V5")
    root.attributes("-topmost", True)
    root.resizable(True, False)

    vars_ = {
        "reg_folder": tk.StringVar(value=cli_folder or ""),
        "baseline_seg": tk.StringVar(),
        "target_seg": tk.StringVar(),
        "raw_tpm": tk.StringVar(),
        "spacing_z": tk.StringVar(value="1.0"),
        "spacing_y": tk.StringVar(value="1.0"),
        "spacing_x": tk.StringVar(value="1.0"),
        "grid_step": tk.StringVar(value="2"),
        "vessel_label": tk.StringVar(value="1"),
        "axis_order": tk.StringVar(value="ZYX"),
        "support_radius": tk.StringVar(value=str(DEFAULT_FIELD_SUPPORT_RADIUS_UM)),
        "jac_sigma": tk.StringVar(value=str(DEFAULT_JACOBIAN_SIGMA_UM)),
        "scale_bar": tk.StringVar(value=str(DEFAULT_SCALE_BAR_UM)),
        "raw_opacity": tk.StringVar(value=str(RAW_POINT_OPACITY)),
        "render_profile": tk.StringVar(value="Safe (recommended)"),
        "make_video": tk.BooleanVar(value=False),
        "camera_json": tk.StringVar(),
    }

    result = {}

    def choose_folder(var):
        p = filedialog.askdirectory(parent=root)
        if p:
            var.set(p)

    def choose_volume(var, infer_spacing=False):
        p = filedialog.askopenfilename(
            parent=root,
            filetypes=[
                ("3D volumes", "*.tif *.tiff *.nii *.nii.gz *.npy *.npz"),
                ("All files", "*.*"),
            ],
        )
        if p:
            var.set(p)
            if infer_spacing:
                inferred = _infer_isotropic_spacing_from_filename(Path(p))
                if inferred is not None:
                    vars_["spacing_z"].set(str(inferred))
                    vars_["spacing_y"].set(str(inferred))
                    vars_["spacing_x"].set(str(inferred))
                vars_["axis_order"].set(_read_tiff_axes_hint(Path(p)))

    def choose_camera():
        p = filedialog.askopenfilename(
            parent=root,
            filetypes=[("JSON", "*.json"), ("All files", "*.*")],
        )
        if p:
            vars_["camera_json"].set(p)

    row = 0
    tk.Label(root, text="Registration output folder").grid(row=row, column=0, sticky="w", padx=8, pady=5)
    tk.Entry(root, textvariable=vars_["reg_folder"], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text="Browse", command=lambda: choose_folder(vars_["reg_folder"])).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text="Baseline segmented volume").grid(row=row, column=0, sticky="w", padx=8, pady=5)
    tk.Entry(root, textvariable=vars_["baseline_seg"], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text="Browse", command=lambda: choose_volume(vars_["baseline_seg"], True)).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text="Target segmented volume").grid(row=row, column=0, sticky="w", padx=8, pady=5)
    tk.Entry(root, textvariable=vars_["target_seg"], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text="Browse", command=lambda: choose_volume(vars_["target_seg"], False)).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text="Raw baseline TPM, optional").grid(row=row, column=0, sticky="w", padx=8, pady=5)
    tk.Entry(root, textvariable=vars_["raw_tpm"], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text="Browse", command=lambda: choose_volume(vars_["raw_tpm"], False)).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text="Optional camera JSON").grid(row=row, column=0, sticky="w", padx=8, pady=5)
    tk.Entry(root, textvariable=vars_["camera_json"], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text="Browse", command=choose_camera).grid(row=row, column=2, padx=8)

    row += 1
    frame = tk.LabelFrame(root, text="Physical geometry")
    frame.grid(row=row, column=0, columnspan=3, sticky="ew", padx=8, pady=8)
    labels = [
        ("Z um/voxel", "spacing_z"),
        ("Y um/voxel", "spacing_y"),
        ("X um/voxel", "spacing_x"),
        ("Registration grid step", "grid_step"),
        ("Vessel label", "vessel_label"),
        ("Axis order", "axis_order"),
    ]
    for i, (lab, key) in enumerate(labels):
        tk.Label(frame, text=lab).grid(row=0, column=i * 2, sticky="e", padx=4, pady=5)
        tk.Entry(frame, textvariable=vars_[key], width=9).grid(row=0, column=i * 2 + 1, padx=4, pady=5)

    row += 1
    frame2 = tk.LabelFrame(root, text="Visualization")
    frame2.grid(row=row, column=0, columnspan=3, sticky="ew", padx=8, pady=8)
    labels2 = [
        ("Field support radius um", "support_radius"),
        ("Jacobian smooth sigma um", "jac_sigma"),
        ("Scale bar um", "scale_bar"),
        ("Raw TPM opacity", "raw_opacity"),
    ]
    for i, (lab, key) in enumerate(labels2):
        tk.Label(frame2, text=lab).grid(row=0, column=i * 2, sticky="e", padx=4, pady=5)
        tk.Entry(frame2, textvariable=vars_[key], width=10).grid(row=0, column=i * 2 + 1, padx=4, pady=5)
    tk.Checkbutton(frame2, text="Also render 360 degree MP4", variable=vars_["make_video"]).grid(
        row=1, column=0, columnspan=4, sticky="w", padx=4, pady=4
    )
    tk.Label(frame2, text="Rendering quality").grid(row=1, column=4, sticky="e", padx=4, pady=4)
    tk.OptionMenu(frame2, vars_["render_profile"], *RENDER_PROFILES.keys()).grid(
        row=1, column=5, columnspan=2, sticky="w", padx=4, pady=4
    )

    row += 1
    info = tk.Label(
        root,
        text=(
            "Important: grid step changes field SPACING, not displacement magnitude. "
            "For grid=2, field spacing is 2x the segmentation spacing. "
            "Use Safe rendering for normal work. High detail is intended only for final exports if your browser remains stable."
        ),
        fg="#444444",
        wraplength=850,
        justify="left",
    )
    info.grid(row=row, column=0, columnspan=3, sticky="w", padx=8, pady=6)

    def submit():
        try:
            reg = Path(vars_["reg_folder"].get().strip())
            base = Path(vars_["baseline_seg"].get().strip())
            target = Path(vars_["target_seg"].get().strip())
            if not reg.is_dir():
                raise ValueError("Choose a valid registration output folder.")
            if not base.is_file():
                raise ValueError("Choose the baseline segmented volume.")
            if not target.is_file():
                raise ValueError("Choose the target segmented volume.")
            spacing = (
                float(vars_["spacing_z"].get()),
                float(vars_["spacing_y"].get()),
                float(vars_["spacing_x"].get()),
            )
            if min(spacing) <= 0:
                raise ValueError("Voxel spacing must be positive.")
            grid = int(vars_["grid_step"].get())
            if grid < 1:
                raise ValueError("Registration grid step must be >= 1.")
            axis = vars_["axis_order"].get().strip().upper()
            if sorted(axis) != ["X", "Y", "Z"]:
                raise ValueError("Axis order must contain X, Y and Z exactly once, e.g. ZYX.")
            raw_text = vars_["raw_tpm"].get().strip()
            cam_text = vars_["camera_json"].get().strip()
            result.update({
                "reg_folder": reg,
                "baseline_seg": base,
                "target_seg": target,
                "raw_tpm": Path(raw_text) if raw_text else None,
                "camera_json": Path(cam_text) if cam_text else None,
                "spacing_zyx": spacing,
                "grid_step": grid,
                "vessel_label": int(vars_["vessel_label"].get()),
                "axis_order": axis,
                "support_radius_um": float(vars_["support_radius"].get()),
                "jac_sigma_um": float(vars_["jac_sigma"].get()),
                "scale_bar_um": float(vars_["scale_bar"].get()),
                "raw_opacity": float(vars_["raw_opacity"].get()),
                "render_profile": vars_["render_profile"].get(),
                "make_video": bool(vars_["make_video"].get()),
            })
            root.destroy()
        except Exception as exc:
            messagebox.showerror("Invalid input", str(exc), parent=root)

    row += 1
    tk.Button(root, text="Build interactive 3D figures", command=submit, width=28).grid(
        row=row, column=0, columnspan=3, pady=12
    )

    root.mainloop()
    if not result:
        raise SystemExit("Viewer cancelled.")
    return result


# -----------------------------------------------------------------------------
# REGISTRATION OUTPUT DISCOVERY
# -----------------------------------------------------------------------------


@dataclass
class RegistrationOutputs:
    dx: Optional[Path] = None
    dy: Optional[Path] = None
    dz: Optional[Path] = None
    magnitude: Optional[Path] = None
    jacobian: Optional[Path] = None
    saved_smoothed_jacobian: Optional[Path] = None

    def report(self) -> str:
        return "\n".join([
            f"dx: {self.dx or 'NOT FOUND'}",
            f"dy: {self.dy or 'NOT FOUND'}",
            f"dz: {self.dz or 'NOT FOUND'}",
            f"magnitude: {self.magnitude or 'NOT FOUND (will compute if components exist)'}",
            f"jacobian: {self.jacobian or 'NOT FOUND'}",
            f"saved smoothed Jacobian: {self.saved_smoothed_jacobian or 'NOT FOUND (will compute)'}",
        ])


def _volume_candidates(folder: Path) -> List[Path]:
    out = []
    for p in folder.rglob("*"):
        if not p.is_file():
            continue
        low = p.name.lower()
        if low.endswith((".tif", ".tiff", ".nii", ".nii.gz", ".npy", ".npz")):
            out.append(p)
    return out


def _pick(files: Sequence[Path], pattern_groups: Sequence[Sequence[str]], reject: Sequence[str] = ()) -> Optional[Path]:
    for group in pattern_groups:
        scored = []
        for p in files:
            low = p.name.lower()
            full = str(p).lower()
            if any(r in low or r in full for r in reject):
                continue
            if all(token in low or token in full for token in group):
                score = sum(token in low for token in group) * 10 - len(p.name) * 0.001
                scored.append((score, p))
        if scored:
            scored.sort(key=lambda x: (-x[0], len(x[1].parts), str(x[1])))
            return scored[0][1]
    return None


def discover_registration_outputs(folder: Path) -> RegistrationOutputs:
    files = _volume_candidates(folder)
    o = RegistrationOutputs()

    #common_reject = ("gt", "ground_truth", "error", "difference", "diff", "endpoint")

    o.dx = _pick(files, [
        ("displacement", "dx"),
        ("displacement", "x", "um"),
        ("residual", "x"),
        ("nonrigid", "x"),
        ("deformable", "x"),
        ("disp", "x"),
    ], reject=())

    o.dy = _pick(files, [
        ("displacement", "dy"),
        ("displacement", "y", "um"),
        ("residual", "y"),
        ("nonrigid", "y"),
        ("deformable", "y"),
        ("disp", "y"),
    ], reject=())

    o.dz = _pick(files, [
        ("displacement", "dz"),
        ("displacement", "z", "um"),
        ("residual", "z"),
        ("nonrigid", "z"),
        ("deformable", "z"),
        ("disp", "z"),
    ], reject=())

    o.magnitude = _pick(files, [
        ("displacement", "magnitude"),
        ("residual", "magnitude"),
        ("nonrigid", "magnitude"),
        ("deformable", "magnitude"),
        ("disp", "magnitude"),
    ], reject=())

    o.saved_smoothed_jacobian = _pick(files, [
        ("jacob", "smooth"),
        ("jacobian", "sigma"),
        ], reject=())

    o.jacobian = _pick(files, [
        ("jacobian", "determinant"),
        ("jacobian",),
        ("jacob",),
    ], reject=())

    return o
    


# -----------------------------------------------------------------------------
# DATASET
# -----------------------------------------------------------------------------


@dataclass
class DistanceMappingDataset:
    reg_folder: Path
    baseline_path: Path
    target_path: Path
    raw_path: Optional[Path]
    spacing_zyx: Tuple[float, float, float]
    grid_step: int
    vessel_label: int
    axis_order: str
    support_radius_um: float
    jac_sigma_um: float
    scale_bar_um: float
    raw_opacity: float
    outputs: RegistrationOutputs = field(init=False)
    cache: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        self.outputs = discover_registration_outputs(self.reg_folder)

    @property
    def field_spacing_zyx(self) -> Tuple[float, float, float]:
        return tuple(float(s) * int(self.grid_step) for s in self.spacing_zyx)

    @property
    def baseline(self) -> np.ndarray:
        if "baseline" not in self.cache:
            self.cache["baseline"] = read_volume(self.baseline_path, self.axis_order)
        return self.cache["baseline"]

    @property
    def target(self) -> np.ndarray:
        if "target" not in self.cache:
            self.cache["target"] = read_volume(self.target_path, self.axis_order)
        return self.cache["target"]

    @property
    def baseline_mask(self) -> np.ndarray:
        if "baseline_mask" not in self.cache:
            arr = self.baseline
            self.cache["baseline_mask"] = segmentation_to_mask(arr, self.vessel_label)
            self.cache.pop("baseline", None)
        return self.cache["baseline_mask"]

    @property
    def target_mask(self) -> np.ndarray:
        if "target_mask" not in self.cache:
            arr = self.target
            self.cache["target_mask"] = segmentation_to_mask(arr, self.vessel_label)
            self.cache.pop("target", None)
        return self.cache["target_mask"]

    @property
    def raw(self) -> Optional[np.ndarray]:
        if self.raw_path is None:
            return None
        # Do not cache the full TPM. A raw stack can be hundreds of MB.
        return read_volume(self.raw_path, self.axis_order)

    def _field(self, key: str, path: Optional[Path]) -> Optional[np.ndarray]:
        if path is None:
            return None
        if key not in self.cache:
            self.cache[key] = read_volume(path, "ZYX").astype(np.float32)
        return self.cache[key]

    def components(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        dx = self._field("dx", self.outputs.dx)
        dy = self._field("dy", self.outputs.dy)
        dz = self._field("dz", self.outputs.dz)
        if dx is None or dy is None or dz is None:
            raise FileNotFoundError(
                "Could not identify all three residual displacement components dx, dy and dz.\n\n"
                + self.outputs.report()
            )
        if not (dx.shape == dy.shape == dz.shape):
            raise ValueError(f"Displacement component shapes differ: dx={dx.shape}, dy={dy.shape}, dz={dz.shape}")
        return dx, dy, dz

    def magnitude(self) -> np.ndarray:
        m = self._field("magnitude", self.outputs.magnitude)
        if m is not None:
            return m
        dx, dy, dz = self.components()
        m = np.sqrt(dx * dx + dy * dy + dz * dz).astype(np.float32)
        self.cache["magnitude"] = m
        return m

    def jacobian(self) -> np.ndarray:
        j = self._field("jacobian", self.outputs.jacobian)
        if j is None:
            raise FileNotFoundError(
                "Jacobian determinant output was not found.\n\n" + self.outputs.report()
            )
        return j

    def smoothed_jacobian(self) -> np.ndarray:
        key = f"jac_smooth_{self.jac_sigma_um:.3f}"
        if key in self.cache:
            return self.cache[key]
        saved = self._field("jacobian_smoothed_saved", self.outputs.saved_smoothed_jacobian)
        if saved is not None and abs(self.jac_sigma_um - DEFAULT_JACOBIAN_SIGMA_UM) < 1e-6:
            self.cache[key] = saved
            return saved
        j = self.jacobian()
        sigma_vox = tuple(float(self.jac_sigma_um) / fs for fs in self.field_spacing_zyx)
        valid = np.isfinite(j)
        numerator = ndi.gaussian_filter(np.where(valid, j, 0.0), sigma=sigma_vox, mode="nearest")
        denominator = ndi.gaussian_filter(valid.astype(np.float32), sigma=sigma_vox, mode="nearest")
        out = np.full_like(j, np.nan, dtype=np.float32)
        good = denominator > 1e-6
        out[good] = numerator[good] / denominator[good]
        self.cache[key] = out
        return out

    def expected_field_shape(self) -> Tuple[int, int, int]:
        # Endpoint-inclusive registration grid: 0, g, 2g, ... plus the boundary
        # node when N is exactly divisible by g.
        return tuple(int(n // self.grid_step + 1) for n in self.baseline_mask.shape)

    def validate(self):
        if self.baseline_mask.shape != self.target_mask.shape:
            raise ValueError(
                f"Baseline and target segmentation shapes differ: "
                f"{self.baseline_mask.shape} vs {self.target_mask.shape}."
            )
        expected = self.expected_field_shape()
        fields = {
            "magnitude": self.magnitude(),
            "Jacobian": self.jacobian(),
        }
        try:
            dx, dy, dz = self.components()
            fields.update({"dx": dx, "dy": dy, "dz": dz})
        except FileNotFoundError:
            pass
        errors = []
        for name, arr in fields.items():
            if tuple(arr.shape) != expected:
                errors.append(f"{name}: {arr.shape}")
        if errors:
            raise ValueError(
                "Registration field shape does not match the selected grid step.\n\n"
                f"Baseline segmentation shape: {self.baseline_mask.shape}\n"
                f"Grid step: {self.grid_step}\n"
                f"Expected field shape: {expected}\n"
                + "\n".join(errors)
                + "\n\nThe viewer does not resize fields blindly. Change the grid step only if the registration was actually run on a different grid."
            )

    def physical_extent_xyz(self) -> Tuple[float, float, float]:
        nz, ny, nx = self.baseline_mask.shape
        sz, sy, sx = self.spacing_zyx
        return (nx * sx, ny * sy, nz * sz)

    def info_text(self) -> str:
        nz, ny, nx = self.baseline_mask.shape
        sx_extent, sy_extent, sz_extent = self.physical_extent_xyz()
        fz, fy, fx = self.field_spacing_zyx
        return (
            f"Segmentation Z,Y,X = {nz} x {ny} x {nx}\n"
            f"Voxel Z,Y,X = {self.spacing_zyx[0]:.4f} x {self.spacing_zyx[1]:.4f} x {self.spacing_zyx[2]:.4f} um\n"
            f"ROI X,Y,Z = {sx_extent:.1f} x {sy_extent:.1f} x {sz_extent:.1f} um\n"
            f"Registration grid step = {self.grid_step}\n"
            f"Field Z,Y,X = {self.expected_field_shape()}\n"
            f"Field spacing Z,Y,X = {fz:.4f} x {fy:.4f} x {fx:.4f} um"
        )


# -----------------------------------------------------------------------------
# GEOMETRY / SUPPORT / SAMPLING
# -----------------------------------------------------------------------------


def mask_mesh(mask: np.ndarray, spacing_zyx: Tuple[float, float, float], step_size: Optional[int] = None):
    step = max(1, int(MESH_STEP if step_size is None else step_size))
    vertices_zyx, faces, _, _ = marching_cubes(
        mask.astype(np.uint8), level=0.5, spacing=spacing_zyx,
        allow_degenerate=False, step_size=step
    )
    xyz = vertices_zyx[:, [2, 1, 0]].astype(np.float32)
    return xyz, faces.astype(np.int32), vertices_zyx.astype(np.float32)


def dataset_mesh(ds: DistanceMappingDataset, target: bool = False):
    key = f"mesh_{'target' if target else 'baseline'}_step{MESH_STEP}"
    if key not in ds.cache:
        mask = ds.target_mask if target else ds.baseline_mask
        ds.cache[key] = mask_mesh(mask, ds.spacing_zyx)
    return ds.cache[key]


def sample_field_on_vertices(
    field: np.ndarray,
    vertices_zyx_um: np.ndarray,
    field_spacing_zyx: Tuple[float, float, float],
) -> np.ndarray:
    fs = np.asarray(field_spacing_zyx, dtype=float)
    coords = (vertices_zyx_um / fs[None, :]).T
    values = ndi.map_coordinates(field.astype(np.float32), coords, order=1, mode="nearest")
    return values.astype(np.float32)


def coarse_vessel_mask(ds: DistanceMappingDataset) -> np.ndarray:
    key = "coarse_vessel_mask"
    if key in ds.cache:
        return ds.cache[key]
    mask = ds.baseline_mask
    g = int(ds.grid_step)
    expanded = ndi.maximum_filter(mask.astype(np.uint8), size=max(1, g), mode="constant")
    expected = ds.expected_field_shape()
    iz = np.minimum(np.arange(expected[0], dtype=np.int64) * g, mask.shape[0] - 1)
    iy = np.minimum(np.arange(expected[1], dtype=np.int64) * g, mask.shape[1] - 1)
    ix = np.minimum(np.arange(expected[2], dtype=np.int64) * g, mask.shape[2] - 1)
    coarse = expanded[np.ix_(iz, iy, ix)].astype(bool)
    ds.cache[key] = coarse
    return coarse


def coarse_vessel_distance_um(ds: DistanceMappingDataset) -> np.ndarray:
    key = "coarse_vessel_distance_um"
    if key in ds.cache:
        return ds.cache[key]
    coarse = coarse_vessel_mask(ds)
    dist = ndi.distance_transform_edt(~coarse, sampling=ds.field_spacing_zyx).astype(np.float32)
    ds.cache[key] = dist
    return dist


def field_coordinates_xyz_selected(ds: DistanceMappingDataset, flat_indices: np.ndarray):
    shape = ds.expected_field_shape()
    fz, fy, fx = ds.field_spacing_zyx
    iz, iy, ix = np.unravel_index(flat_indices, shape)
    return (
        ix.astype(np.float32) * fx,
        iy.astype(np.float32) * fy,
        iz.astype(np.float32) * fz,
    )


def supported_flat_indices(ds: DistanceMappingDataset, field: np.ndarray) -> np.ndarray:
    dist = coarse_vessel_distance_um(ds)
    good = np.isfinite(field) & np.isfinite(dist) & (dist <= ds.support_radius_um)
    return np.flatnonzero(good.ravel())


def sample_indices_preserve_extremes(
    values: np.ndarray,
    candidate_indices: np.ndarray,
    max_points: int,
    center: Optional[float] = None,
    seed: int = 42,
) -> np.ndarray:
    if len(candidate_indices) <= max_points:
        return candidate_indices
    vals = values.ravel()[candidate_indices]
    score = np.abs(vals - center) if center is not None else vals
    n_extreme = min(max(500, int(max_points * 0.20)), max_points // 2)
    extreme_local = np.argpartition(score, -n_extreme)[-n_extreme:]
    extreme = candidate_indices[extreme_local]
    n_random = max_points - len(extreme)
    rng = np.random.default_rng(seed)
    random_local = rng.choice(len(candidate_indices), size=min(n_random * 2, len(candidate_indices)), replace=False)
    combined = np.unique(np.concatenate([extreme, candidate_indices[random_local]]))
    if len(combined) > max_points:
        # Keep all extremes, then trim only the random contribution.
        extreme_set = set(extreme.tolist())
        others = np.array([x for x in combined if int(x) not in extreme_set], dtype=candidate_indices.dtype)
        need = max_points - len(extreme)
        if len(others) > need:
            others = rng.choice(others, size=need, replace=False)
        combined = np.concatenate([extreme, others])
    return combined[:max_points]


def metric_limits(values: np.ndarray, kind: str) -> Tuple[float, float]:
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return (0.0, 1.0)
    if kind == "displacement":
        hi = float(np.nanpercentile(finite, DISPLACEMENT_CLIP_PERCENTILE))
        if not np.isfinite(hi) or hi <= 0:
            hi = max(float(np.nanmax(finite)), 1.0)
        return (0.0, hi)
    if kind == "jacobian":
        lo = float(np.nanpercentile(finite, 100.0 - JACOBIAN_CLIP_PERCENTILE))
        hi = float(np.nanpercentile(finite, JACOBIAN_CLIP_PERCENTILE))
        half = max(abs(1.0 - lo), abs(hi - 1.0), 0.01)
        return (1.0 - half, 1.0 + half)
    raise ValueError(kind)


# -----------------------------------------------------------------------------
# PLOTLY TRACES
# -----------------------------------------------------------------------------


def baseline_mesh_trace(ds: DistanceMappingDataset, opacity=BASE_SURFACE_OPACITY, visible=True, name="Baseline vessels"):
    xyz, faces, _ = dataset_mesh(ds, target=False)
    return go.Mesh3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color="rgb(205,205,205)", opacity=opacity,
        flatshading=False, name=name, visible=visible,
        hovertemplate="Baseline vessel surface<extra></extra>",
        lighting=dict(ambient=0.55, diffuse=0.75, specular=0.18, roughness=0.65),
    )


def target_mesh_trace(ds: DistanceMappingDataset, opacity=TARGET_SURFACE_OPACITY, visible="legendonly"):
    xyz, faces, _ = dataset_mesh(ds, target=True)
    return go.Mesh3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color="rgb(45,165,220)", opacity=opacity,
        flatshading=False, name="Target segmentation", visible=visible,
        hovertemplate="User-selected target segmentation<extra></extra>",
        lighting=dict(ambient=0.55, diffuse=0.70, specular=0.15, roughness=0.70),
    )


def scalar_surface_trace(ds: DistanceMappingDataset, field: np.ndarray, metric: str, name: str):
    xyz, faces, vertices_zyx = dataset_mesh(ds, target=False)
    values = sample_field_on_vertices(field, vertices_zyx, ds.field_spacing_zyx)
    if metric == "displacement":
        cmin, cmax = metric_limits(field, "displacement")
        colorscale = "Viridis"
        colorbar = dict(title="Displacement (um)", thickness=18, len=0.70)
        cmid = None
    else:
        cmin, cmax = metric_limits(field, "jacobian")
        colorscale = "RdBu_r"
        colorbar = dict(title="Jacobian J", thickness=18, len=0.70)
        cmid = 1.0
    kwargs = dict(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        intensity=values,
        intensitymode="vertex",
        colorscale=colorscale,
        cmin=cmin,
        cmax=cmax,
        colorbar=colorbar,
        opacity=0.98,
        flatshading=False,
        name=name,
        showscale=True,
        hovertemplate=(
            "X: %{x:.1f} um<br>Y: %{y:.1f} um<br>Z: %{z:.1f} um<br>"
            + ("|u|: %{intensity:.4f} um" if metric == "displacement" else "J: %{intensity:.4f}")
            + "<extra></extra>"
        ),
        lighting=dict(ambient=0.45, diffuse=0.75, specular=0.16, roughness=0.70),
    )
    if cmid is not None:
        kwargs["cmid"] = cmid
    return go.Mesh3d(**kwargs)


def field_cloud_trace(ds: DistanceMappingDataset, field: np.ndarray, metric: str, name: str, visible="legendonly"):
    candidates = supported_flat_indices(ds, field)
    if metric == "jacobian":
        keep = sample_indices_preserve_extremes(field, candidates, MAX_FIELD_POINTS, center=1.0)
        cmin, cmax = metric_limits(field, "jacobian")
        colorscale = "RdBu_r"
        cmid = 1.0
        unit_text = "J"
    else:
        keep = sample_indices_preserve_extremes(field, candidates, MAX_FIELD_POINTS, center=None)
        cmin, cmax = metric_limits(field, "displacement")
        colorscale = "Viridis"
        cmid = None
        unit_text = "|u| (um)"
    X, Y, Z = field_coordinates_xyz_selected(ds, keep)
    flat = field.ravel()
    dist = coarse_vessel_distance_um(ds).ravel()
    kwargs = dict(
        x=X, y=Y, z=Z,
        mode="markers", name=name, visible=visible,
        customdata=np.column_stack([flat[keep], dist[keep]]),
        marker=dict(
            size=FIELD_POINT_SIZE, opacity=FIELD_POINT_OPACITY,
            color=flat[keep], colorscale=colorscale,
            cmin=cmin, cmax=cmax, showscale=False,
        ),
        hovertemplate=(
            "X: %{x:.1f} um<br>Y: %{y:.1f} um<br>Z: %{z:.1f} um<br>"
            + unit_text + ": %{customdata[0]:.4f}<br>Nearest vessel: %{customdata[1]:.1f} um<extra></extra>"
        ),
    )
    if cmid is not None:
        kwargs["marker"]["cmid"] = cmid
    return go.Scatter3d(**kwargs)


def cone_trace(ds: DistanceMappingDataset, visible=True, scene="scene"):
    dx, dy, dz = ds.components()
    mag = ds.magnitude()
    candidates = supported_flat_indices(ds, mag)
    keep = sample_indices_preserve_extremes(mag, candidates, MAX_CONE_POINTS)
    X, Y, Z = field_coordinates_xyz_selected(ds, keep)
    flat_mag = mag.ravel()
    dist = coarse_vessel_distance_um(ds).ravel()
    cmin, cmax = metric_limits(mag, "displacement")
    return go.Cone(
        x=X, y=Y, z=Z,
        u=dx.ravel()[keep], v=dy.ravel()[keep], w=dz.ravel()[keep],
        scene=scene, name="Residual displacement direction", visible=visible,
        anchor="tail", opacity=CONE_OPACITY,
        sizemode="absolute", sizeref=max(6.0, min(14.0, ds.scale_bar_um / 4.0)),
        colorscale="Viridis", cmin=cmin, cmax=cmax,
        colorbar=dict(title="Displacement (um)", thickness=18, len=0.68),
        customdata=np.column_stack([flat_mag[keep], dist[keep]]),
        hovertemplate=(
            "X: %{x:.1f} um<br>Y: %{y:.1f} um<br>Z: %{z:.1f} um<br>"
            "|u|: %{customdata[0]:.4f} um<br>"
            "u_x: %{u:.4f} um<br>u_y: %{v:.4f} um<br>u_z: %{w:.4f} um<br>"
            "Nearest vessel: %{customdata[1]:.1f} um<extra></extra>"
        ),
    )


def raw_tpm_trace(ds: DistanceMappingDataset):
    if ds.raw_path is None:
        return None
    cache_key = f"raw_trace_points_{MAX_RAW_POINTS}"
    cached = ds.cache.get(cache_key)
    if cached is None:
        arr = np.asarray(ds.raw, dtype=np.float32)
        finite = np.isfinite(arr)
        if not finite.any():
            return None

        # Critical memory fix: spatially subsample BEFORE creating threshold masks
        # or coordinate lists. The old code could create tens of millions of XYZ rows.
        target_candidates = max(MAX_RAW_POINTS * 8, 20_000)
        step = max(1, int(math.ceil((arr.size / target_candidates) ** (1.0 / 3.0))))
        small = arr[::step, ::step, ::step]
        small_finite = np.isfinite(small)
        vals_finite = small[small_finite]
        if vals_finite.size == 0:
            return None
        low = float(np.nanmin(vals_finite))
        useful = vals_finite[vals_finite > low]
        threshold = float(np.nanpercentile(useful if useful.size else vals_finite, 55.0))
        mask = small_finite & (small >= threshold)
        coords = np.argwhere(mask)
        vals = small[mask]
        if len(coords) > MAX_RAW_POINTS:
            rng = np.random.default_rng(42)
            keep = rng.choice(len(coords), size=MAX_RAW_POINTS, replace=False)
            coords = coords[keep]
            vals = vals[keep]
        # Convert subsampled indices back to original voxel indices.
        coords = coords.astype(np.float32) * float(step)
        z, y, x = coords[:, 0], coords[:, 1], coords[:, 2]
        sz, sy, sx = ds.spacing_zyx
        cached = (x * sx, y * sy, z * sz, vals.astype(np.float32))
        ds.cache[cache_key] = cached
        del arr, small, mask, coords
        gc.collect()

    x, y, z, vals = cached
    return go.Scatter3d(
        x=x, y=y, z=z,
        mode="markers", name="Raw baseline TPM", visible="legendonly",
        marker=dict(
            size=RAW_POINT_SIZE, opacity=float(ds.raw_opacity),
            color=vals, colorscale="Gray", reversescale=True, showscale=False,
        ),
        hovertemplate="Raw TPM<br>X: %{x:.1f} um<br>Y: %{y:.1f} um<br>Z: %{z:.1f} um<extra></extra>",
    )


def bounding_box_trace(ds: DistanceMappingDataset, scene="scene", visible=True):
    xmax, ymax, zmax = ds.physical_extent_xyz()
    corners = np.array([
        [0, 0, 0], [xmax, 0, 0], [xmax, ymax, 0], [0, ymax, 0],
        [0, 0, zmax], [xmax, 0, zmax], [xmax, ymax, zmax], [0, ymax, zmax],
    ], dtype=float)
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    x, y, z = [], [], []
    for a, b in edges:
        x += [corners[a,0], corners[b,0], None]
        y += [corners[a,1], corners[b,1], None]
        z += [corners[a,2], corners[b,2], None]
    return go.Scatter3d(
        x=x, y=y, z=z, mode="lines", scene=scene,
        line=dict(color="rgba(110,110,110,0.60)", width=2),
        name="ROI bounds", visible=visible,
        hoverinfo="skip", showlegend=False,
    )


def scale_bar_trace(ds: DistanceMappingDataset, scene="scene"):
    xmax, ymax, zmax = ds.physical_extent_xyz()
    length = min(float(ds.scale_bar_um), xmax * 0.35)
    margin_x = xmax * 0.07
    margin_y = ymax * 0.07
    z = zmax * 0.04
    return go.Scatter3d(
        x=[margin_x, margin_x + length, margin_x + length / 2],
        y=[margin_y, margin_y, margin_y],
        z=[z, z, z],
        mode="lines+text", scene=scene,
        line=dict(color="black", width=8),
        text=["", "", f"{length:g} um"],
        textposition="top center",
        textfont=dict(color="black", size=13),
        name="Scale bar", showlegend=False, hoverinfo="skip",
    )


# -----------------------------------------------------------------------------
# LAYOUT / HTML ENHANCEMENTS
# -----------------------------------------------------------------------------


def scene_layout(ds: DistanceMappingDataset, camera=None):
    xmax, ymax, zmax = ds.physical_extent_xyz()
    return dict(
        xaxis=dict(title="X (um)", range=[0, xmax], showbackground=False, zeroline=False),
        yaxis=dict(title="Y (um)", range=[0, ymax], showbackground=False, zeroline=False),
        zaxis=dict(title="Z (um)", range=[0, zmax], showbackground=False, zeroline=False),
        aspectmode="data",
        camera=camera or CAMERAS["Oblique A"],
        bgcolor="rgba(255,255,255,1)",
    )


def camera_menu(scene_name="scene"):
    buttons = []
    for label, camera in CAMERAS.items():
        buttons.append(dict(
            label=label,
            method="relayout",
            args=[{f"{scene_name}.camera": camera}],
        ))
    return dict(
        type="buttons", direction="right",
        x=0.0, y=1.095, xanchor="left", yanchor="top",
        showactive=False, buttons=buttons[:5],
    )


def opacity_menu(trace_index=0, x=0.0):
    return dict(
        type="buttons", direction="right", x=x, y=1.035,
        xanchor="left", yanchor="top", showactive=False,
        buttons=[
            dict(label=label, method="restyle", args=[{"opacity": value}, [trace_index]])
            for label, value in OPACITY_PRESETS.items()
        ],
    )


def common_config(filename):
    return {
        "displaylogo": False,
        "responsive": True,
        "scrollZoom": True,
        "toImageButtonOptions": {
            "format": "png",
            "filename": filename,
            "scale": SCREENSHOT_SCALE,
        },
    }


def dimensions_subtitle(ds: DistanceMappingDataset) -> str:
    xmax, ymax, zmax = ds.physical_extent_xyz()
    return (
        f"ROI X x Y x Z = {xmax:.1f} x {ymax:.1f} x {zmax:.1f} um | "
        f"grid={ds.grid_step} | field={ds.expected_field_shape()}"
    )


def add_context_traces(fig: go.Figure, ds: DistanceMappingDataset, include_target=True, include_raw=True, scene="scene"):
    if include_target:
        tr = target_mesh_trace(ds, visible="legendonly")
        tr.scene = scene
        fig.add_trace(tr)
    if include_raw and ds.raw_path is not None:
        tr = raw_tpm_trace(ds)
        if tr is not None:
            tr.scene = scene
            fig.add_trace(tr)
    fig.add_trace(bounding_box_trace(ds, scene=scene))
    fig.add_trace(scale_bar_trace(ds, scene=scene))


def load_camera_json(path: Optional[Path]):
    if path is None:
        return CAMERAS["Oblique A"]
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "camera" in data:
            data = data["camera"]
        if "eye" in data:
            return data
    except Exception as exc:
        warnings.warn(f"Could not read camera JSON {path}: {exc}")
    return CAMERAS["Oblique A"]


def inject_browser_controls(html: str, sync_scenes=False) -> str:
    """Inject a full interactive figure-control panel into the Plotly HTML."""
    cameras_json = json.dumps(list(CAMERAS.values()))
    sync_code = """
  gd.on('plotly_relayout', function(ev) {
    if (syncing) return;
    const key = Object.keys(ev).find(k => k.endsWith('.camera'));
    if (!key) return;
    const cam = ev[key];
    syncing = true;
    const update = {};
    sceneNames().forEach(n => {
      if (n + '.camera' !== key) update[n + '.camera'] = cam;
    });
    Plotly.relayout(gd, update).then(() => { syncing = false; });
  });
""" if sync_scenes else ""

    script = r'''
<style>
#dmv5-controls {position:fixed;right:12px;top:12px;z-index:10000;width:300px;max-height:calc(100vh - 24px);overflow-y:auto;box-sizing:border-box;background:rgba(255,255,255,.96);color:#222;border:1px solid #b8b8b8;border-radius:9px;padding:10px;font:12px/1.35 Arial,sans-serif;box-shadow:0 3px 14px rgba(0,0,0,.14)}
#dmv5-controls.dark{background:rgba(25,25,25,.96);color:#eee;border-color:#666}
#dmv5-controls *{box-sizing:border-box}#dmv5-controls button,#dmv5-controls select,#dmv5-controls input[type="number"],#dmv5-controls input[type="color"]{font:inherit}
#dmv5-controls button{min-height:28px;padding:4px 7px;border-radius:5px;border:1px solid #aaa;background:#f7f7f7;cursor:pointer}
#dmv5-controls.dark button{background:#3a3a3a;color:#eee;border-color:#777}#dmv5-controls button.active{outline:2px solid #4b83d1;outline-offset:-2px}
#dmv5-controls .dm-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}#dmv5-controls .dm-title{font-weight:700;font-size:13px}
#dmv5-controls .dm-section{border-top:1px solid #d0d0d0;padding-top:7px;margin-top:8px}#dmv5-controls.dark .dm-section{border-top-color:#555}#dmv5-controls .dm-section-title{font-weight:700;margin-bottom:5px}
#dmv5-controls .dm-row{display:grid;grid-template-columns:1fr 1fr 1fr;gap:5px;align-items:center;margin:4px 0}#dmv5-controls .dm-row.two{grid-template-columns:1fr 1fr}#dmv5-controls .dm-row.labelcontrol{grid-template-columns:1.35fr 1fr}
#dmv5-controls label{min-width:0}#dmv5-controls input[type="range"]{width:100%}#dmv5-controls input[type="number"],#dmv5-controls select{width:100%;min-height:27px}#dmv5-controls input[type="color"]{width:100%;height:28px;border:1px solid #aaa;padding:1px;background:transparent}
#dmv5-controls .dm-layer-list{max-height:190px;overflow-y:auto;border:1px solid #ddd;border-radius:5px;padding:5px}#dmv5-controls.dark .dm-layer-list{border-color:#555}#dmv5-controls .dm-layer{display:flex;align-items:flex-start;gap:6px;margin:3px 0}#dmv5-controls .dm-layer span{overflow-wrap:anywhere}
#dmv5-controls .dm-note{color:#666;font-size:11px;margin-top:4px}#dmv5-controls.dark .dm-note{color:#bbb}#dmv5-controls.collapsed .dm-body{display:none}#dmv5-controls.collapsed{width:auto;max-height:none}
</style>
<script>
(function() {
  const gd = document.querySelector('.plotly-graph-div');
  if (!gd) return;
  const cameras = __CAMERAS__;
  const screenshotScale = __SCREENSHOT_SCALE__;
  let rotating=false,timer=null,syncing=false;
  const flipState={x:false,y:false,z:false};
  const originalAxisRanges={};

  function sceneNames(){const names=['scene','scene2','scene3','scene4'];return names.filter(n=>gd._fullLayout&&gd._fullLayout[n]);}
  function setCamera(cam){const update={};sceneNames().forEach(n=>update[n+'.camera']=cam);Plotly.relayout(gd,update);}
  function currentCamera(){const s=gd._fullLayout&&gd._fullLayout.scene;return s&&s.camera?s.camera:cameras[0];}
  function saveCamera(){const cam=currentCamera();try{localStorage.setItem('distance_mapping_camera_v5',JSON.stringify(cam));}catch(e){}const blob=new Blob([JSON.stringify({camera:cam},null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='camera_state.json';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),500);}
  function restoreCamera(){try{const text=localStorage.getItem('distance_mapping_camera_v5');if(text)setCamera(JSON.parse(text));}catch(e){}}
  function toggleRotation(){rotating=!rotating;if(!rotating){if(timer)clearInterval(timer);timer=null;return;}let angle=0;timer=setInterval(()=>{angle+=.025;const r=2.05;setCamera({eye:{x:r*Math.cos(angle),y:r*Math.sin(angle),z:1.15},up:{x:0,y:0,z:1}});},45);}

  function traceName(t){return String(t.name||'').toLowerCase();}
  function isRaw(i){return traceName(gd.data[i]).includes('raw baseline tpm');}
  function isTarget(i){const n=traceName(gd.data[i]);return n.includes('target segmentation')||n.includes('rigid target');}
  function isBaseline(i){const n=traceName(gd.data[i]);if(isTarget(i))return false;return n.includes('baseline')||n.includes('fixed vessels')||n.includes('vessel anatomy');}
  function isFieldCloud(i){return traceName(gd.data[i]).includes('coarse registration field');}
  function isVector(i){return gd.data[i].type==='cone'||traceName(gd.data[i]).includes('direction');}
  function isBounds(i){return traceName(gd.data[i]).includes('roi bounds');}
  function isScaleBar(i){return traceName(gd.data[i]).includes('scale bar');}
  function isQuantitativeMesh(i){const t=gd.data[i];return t.type==='mesh3d'&&t.intensity!==undefined&&t.intensity!==null;}
  function isQuantitative(i){if(isRaw(i))return false;return isQuantitativeMesh(i)||isFieldCloud(i)||isVector(i);}
  function indices(pred){const out=[];gd.data.forEach((t,i)=>{if(pred(i))out.push(i);});return out;}

  const originalScales=gd.data.map(t=>{let cmin=null,cmax=null,colorscale=null,reversescale=false;if(t.type==='mesh3d'){cmin=t.cmin;cmax=t.cmax;colorscale=t.colorscale;reversescale=!!t.reversescale;}else if(t.type==='scatter3d'&&t.marker){cmin=t.marker.cmin;cmax=t.marker.cmax;colorscale=t.marker.colorscale;reversescale=!!t.marker.reversescale;}else if(t.type==='cone'){cmin=t.cmin;cmax=t.cmax;colorscale=t.colorscale;reversescale=!!t.reversescale;}return{cmin,cmax,colorscale,reversescale};});

  function restyleOpacity(pred,value){const idx=indices(pred);if(idx.length)Plotly.restyle(gd,{opacity:Number(value)},idx);}
  function restyleColor(pred,color){const idx=indices(pred);if(idx.length)Plotly.restyle(gd,{color:color},idx);}
  function firstOpacity(pred,fallback){const idx=indices(pred);if(!idx.length)return fallback;const v=gd.data[idx[0]].opacity;return (v===undefined||v===null)?fallback:Number(v);}
  function cssColorToHex(value,fallback){if(!value)return fallback;if(/^#[0-9a-f]{6}$/i.test(value))return value;const m=String(value).match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i);if(!m)return fallback;return '#'+[m[1],m[2],m[3]].map(v=>Math.max(0,Math.min(255,Number(v))).toString(16).padStart(2,'0')).join('');}
  function firstColor(pred,fallback){const idx=indices(pred);if(!idx.length)return fallback;return cssColorToHex(gd.data[idx[0]].color,fallback);}
  function traceScale(i){const t=gd.data[i];if(t.type==='mesh3d')return[t.cmin,t.cmax];if(t.type==='scatter3d'&&t.marker)return[t.marker.cmin,t.marker.cmax];if(t.type==='cone')return[t.cmin,t.cmax];return[null,null];}

  function applyScale(lo,hi){lo=Number(lo);hi=Number(hi);if(!Number.isFinite(lo)||!Number.isFinite(hi)||hi<=lo){alert('Scale maximum must be greater than scale minimum.');return;}indices(isQuantitative).forEach(i=>{const t=gd.data[i],name=traceName(t);if(t.type==='mesh3d'){const u={cmin:lo,cmax:hi};if(name.includes('jacobian')&&lo<=1&&hi>=1)u.cmid=1;Plotly.restyle(gd,u,[i]);}else if(t.type==='scatter3d'){const u={'marker.cmin':lo,'marker.cmax':hi};if(name.includes('jacobian')&&lo<=1&&hi>=1)u['marker.cmid']=1;Plotly.restyle(gd,u,[i]);}else if(t.type==='cone'){Plotly.restyle(gd,{cmin:lo,cmax:hi},[i]);}});}
  function resetScale(){indices(isQuantitative).forEach(i=>{const t=gd.data[i],o=originalScales[i];if(t.type==='mesh3d')Plotly.restyle(gd,{cmin:o.cmin,cmax:o.cmax},[i]);else if(t.type==='scatter3d')Plotly.restyle(gd,{'marker.cmin':o.cmin,'marker.cmax':o.cmax},[i]);else if(t.type==='cone')Plotly.restyle(gd,{cmin:o.cmin,cmax:o.cmax},[i]);});setScaleInputsFromFirst();}
  function applyPalette(value){if(!value||value==='__keep__')return;let scale=value,reverse=false;if(value==='RdBu_reversed'){scale='RdBu';reverse=true;}indices(isQuantitative).forEach(i=>{const t=gd.data[i];if(t.type==='mesh3d')Plotly.restyle(gd,{colorscale:scale,reversescale:reverse},[i]);else if(t.type==='scatter3d')Plotly.restyle(gd,{'marker.colorscale':scale,'marker.reversescale':reverse},[i]);else if(t.type==='cone')Plotly.restyle(gd,{colorscale:scale,reversescale:reverse},[i]);});}

  function flipAxis(axis){flipState[axis]=!flipState[axis];const update={};sceneNames().forEach(n=>{const ax=gd._fullLayout[n]&&gd._fullLayout[n][axis+'axis'];if(!ax||!ax.range)return;const r=ax.range.slice();update[n+'.'+axis+'axis.range']=[r[1],r[0]];});Plotly.relayout(gd,update);const b=document.getElementById('dm-flip-'+axis);if(b)b.classList.toggle('active',flipState[axis]);}

  function captureOriginalRanges(){sceneNames().forEach(n=>{originalAxisRanges[n]={};['x','y','z'].forEach(a=>{const ax=gd._fullLayout[n]&&gd._fullLayout[n][a+'axis'];if(ax&&ax.range){const r=ax.range.slice().map(Number);originalAxisRanges[n][a]=[Math.min(r[0],r[1]),Math.max(r[0],r[1])];}});});}
  function structuralRange(full,preset){const lo=full[0],hi=full[1],span=hi-lo;if(preset==='first')return[lo,lo+.5*span];if(preset==='middle')return[lo+.25*span,lo+.75*span];if(preset==='last')return[lo+.5*span,hi];if(preset==='thin')return[lo+.375*span,lo+.625*span];return[lo,hi];}
  function applyStructuralVisibility(axis,preset){const update={};sceneNames().forEach(n=>{const full=originalAxisRanges[n]&&originalAxisRanges[n][axis];if(!full)return;let r=structuralRange(full,preset);if(flipState[axis])r=[r[1],r[0]];update[n+'.'+axis+'axis.range']=r;});Plotly.relayout(gd,update);}
  function setBackground(mode){const black=mode==='black',bg=black?'#000000':'#ffffff',fg=black?'#ffffff':'#111111',grid=black?'rgba(255,255,255,.16)':'rgba(0,0,0,.12)';const update={paper_bgcolor:bg,plot_bgcolor:bg,'font.color':fg,'legend.font.color':fg,'title.font.color':fg};sceneNames().forEach(n=>{update[n+'.bgcolor']=bg;['xaxis','yaxis','zaxis'].forEach(a=>{update[n+'.'+a+'.color']=fg;update[n+'.'+a+'.gridcolor']=grid;update[n+'.'+a+'.zerolinecolor']=grid;});});Plotly.relayout(gd,update);const si=indices(isScaleBar);if(si.length)Plotly.restyle(gd,{'line.color':fg,'textfont.color':fg},si);const bi=indices(isBounds);if(bi.length)Plotly.restyle(gd,{'line.color':black?'rgba(230,230,230,.72)':'rgba(90,90,90,.62)'},bi);const p=document.getElementById('dmv5-controls');if(p)p.classList.toggle('dark',black);}

  function make(tag,attrs={},text=''){const el=document.createElement(tag);Object.entries(attrs).forEach(([k,v])=>{if(k==='class')el.className=v;else if(k==='checked')el.checked=!!v;else if(k==='value')el.value=v;else el.setAttribute(k,v);});if(text)el.textContent=text;return el;}
  const panel=make('div',{id:'dmv5-controls'}),head=make('div',{class:'dm-head'});head.appendChild(make('div',{class:'dm-title'},'Figure controls'));const collapse=make('button',{type:'button'},'−');collapse.addEventListener('click',()=>{panel.classList.toggle('collapsed');collapse.textContent=panel.classList.contains('collapsed')?'+':'−';});head.appendChild(collapse);panel.appendChild(head);const body=make('div',{class:'dm-body'});panel.appendChild(body);
  function section(title){const s=make('div',{class:'dm-section'});s.appendChild(make('div',{class:'dm-section-title'},title));body.appendChild(s);return s;}

  let s=section('Orientation'),row=make('div',{class:'dm-row'});['x','y','z'].forEach(axis=>{const b=make('button',{type:'button',id:'dm-flip-'+axis},'Flip '+axis.toUpperCase());b.addEventListener('click',()=>flipAxis(axis));row.appendChild(b);});s.appendChild(row);row=make('div',{class:'dm-row two'});const resetCam=make('button',{type:'button'},'Reset camera');resetCam.addEventListener('click',()=>setCamera(cameras[0]));const rotate=make('button',{type:'button'},'Rotate');rotate.addEventListener('click',toggleRotation);row.appendChild(resetCam);row.appendChild(rotate);s.appendChild(row);

  s=section('Structural visibility');const svAxis=make('select');[['z','Z depth'],['y','Y depth'],['x','X depth']].forEach(([v,l])=>svAxis.appendChild(make('option',{value:v},l)));s.appendChild(svAxis);row=make('div',{class:'dm-row two'});const svFull=make('button',{type:'button'},'Full volume'),svMid=make('button',{type:'button'},'Middle 50%');svFull.addEventListener('click',()=>applyStructuralVisibility(svAxis.value,'full'));svMid.addEventListener('click',()=>applyStructuralVisibility(svAxis.value,'middle'));row.appendChild(svFull);row.appendChild(svMid);s.appendChild(row);row=make('div',{class:'dm-row two'});const svFirst=make('button',{type:'button'},'First 50%'),svLast=make('button',{type:'button'},'Last 50%');svFirst.addEventListener('click',()=>applyStructuralVisibility(svAxis.value,'first'));svLast.addEventListener('click',()=>applyStructuralVisibility(svAxis.value,'last'));row.appendChild(svFirst);row.appendChild(svLast);s.appendChild(row);const svThin=make('button',{type:'button'},'Thin middle slab (25%)');svThin.addEventListener('click',()=>applyStructuralVisibility(svAxis.value,'thin'));s.appendChild(svThin);s.appendChild(make('div',{class:'dm-note'},'This clips the displayed volume along one axis without changing the registration data.'));

  s=section('Background');const bgSelect=make('select');[['white','White'],['black','Black']].forEach(([v,l])=>bgSelect.appendChild(make('option',{value:v},l)));bgSelect.addEventListener('change',()=>setBackground(bgSelect.value));s.appendChild(bgSelect);

  function addColorControl(sectionNode,label,initial,pred){const r=make('div',{class:'dm-row labelcontrol'});r.appendChild(make('label',{},label));const inp=make('input',{type:'color',value:initial});inp.addEventListener('input',()=>restyleColor(pred,inp.value));r.appendChild(inp);sectionNode.appendChild(r);}
  function addOpacityControl(sectionNode,label,initial,pred){const r=make('div',{class:'dm-row labelcontrol'}),lab=make('label',{},label+' '),val=make('span',{},Number(initial).toFixed(2));lab.appendChild(val);const inp=make('input',{type:'range',min:'0',max:'1',step:'.01',value:String(initial)});inp.addEventListener('input',()=>{val.textContent=Number(inp.value).toFixed(2);restyleOpacity(pred,inp.value);});r.appendChild(lab);r.appendChild(inp);sectionNode.appendChild(r);}

  s=section('Segmented vessels');addColorControl(s,'Baseline colour',firstColor(isBaseline,'#cdcdcd'),isBaseline);addOpacityControl(s,'Baseline opacity',firstOpacity(isBaseline,.52),isBaseline);addColorControl(s,'Target colour',firstColor(isTarget,'#2da5dc'),isTarget);addOpacityControl(s,'Target opacity',firstOpacity(isTarget,.30),isTarget);

  s=section('Deformation map');const pr=make('div',{class:'dm-row labelcontrol'});pr.appendChild(make('label',{},'Heatmap palette'));const palette=make('select');[['__keep__','Keep current'],['Viridis','Viridis'],['Cividis','Cividis'],['Plasma','Plasma'],['Inferno','Inferno'],['Turbo','Turbo'],['Jet','Jet'],['Hot','Hot'],['RdBu','RdBu'],['RdBu_reversed','RdBu reversed'],['Picnic','Picnic']].forEach(([v,l])=>palette.appendChild(make('option',{value:v},l)));palette.addEventListener('change',()=>applyPalette(palette.value));pr.appendChild(palette);s.appendChild(pr);addOpacityControl(s,'Heatmap surface',firstOpacity(isQuantitativeMesh,.98),isQuantitativeMesh);addOpacityControl(s,'Field cloud',firstOpacity(isFieldCloud,.26),isFieldCloud);addOpacityControl(s,'Vectors',firstOpacity(isVector,.62),isVector);addOpacityControl(s,'Raw TPM',firstOpacity(isRaw,.11),isRaw);

  const scaleRow=make('div',{class:'dm-row'}),minInput=make('input',{type:'number',step:'any',id:'dm-scale-min'}),maxInput=make('input',{type:'number',step:'any',id:'dm-scale-max'}),applyButton=make('button',{type:'button'},'Apply');applyButton.addEventListener('click',()=>applyScale(minInput.value,maxInput.value));scaleRow.appendChild(minInput);scaleRow.appendChild(maxInput);scaleRow.appendChild(applyButton);s.appendChild(make('div',{class:'dm-note'},'Colour scale minimum / maximum'));s.appendChild(scaleRow);const autoScale=make('button',{type:'button'},'Restore original scale');autoScale.addEventListener('click',resetScale);s.appendChild(autoScale);
  function setScaleInputsFromFirst(){const q=indices(isQuantitative);if(!q.length){minInput.disabled=true;maxInput.disabled=true;applyButton.disabled=true;return;}const [lo,hi]=traceScale(q[0]);if(lo!==undefined&&lo!==null)minInput.value=Number(lo).toPrecision(6);if(hi!==undefined&&hi!==null)maxInput.value=Number(hi).toPrecision(6);}setScaleInputsFromFirst();

  s=section('Layers');row=make('div',{class:'dm-row two'});const showAll=make('button',{type:'button'},'Show all'),hideAll=make('button',{type:'button'},'Hide all');row.appendChild(showAll);row.appendChild(hideAll);s.appendChild(row);const layerList=make('div',{class:'dm-layer-list'});s.appendChild(layerList);
  function rebuildLayers(){layerList.innerHTML='';gd.data.forEach((t,i)=>{const r=make('label',{class:'dm-layer'}),cb=make('input',{type:'checkbox'});cb.checked=t.visible!==false&&t.visible!=='legendonly';cb.addEventListener('change',()=>Plotly.restyle(gd,{visible:cb.checked?true:false},[i]));const sceneLabel=t.scene&&t.scene!=='scene'?' ['+t.scene+']':'';r.appendChild(cb);r.appendChild(make('span',{},(t.name||('Layer '+(i+1)))+sceneLabel));layerList.appendChild(r);});}rebuildLayers();
  showAll.addEventListener('click',()=>{const idx=gd.data.map((_,i)=>i);Plotly.restyle(gd,{visible:true},idx).then(rebuildLayers);});hideAll.addEventListener('click',()=>{const idx=gd.data.map((_,i)=>i);Plotly.restyle(gd,{visible:false},idx).then(rebuildLayers);});

  s=section('Camera / export');row=make('div',{class:'dm-row'});const save=make('button',{type:'button'},'Save camera');save.addEventListener('click',saveCamera);const restore=make('button',{type:'button'},'Restore');restore.addEventListener('click',restoreCamera);const png=make('button',{type:'button'},'PNG');png.addEventListener('click',()=>Plotly.downloadImage(gd,{format:'png',scale:screenshotScale,filename:'distance_mapping_3d'}));row.appendChild(save);row.appendChild(restore);row.appendChild(png);s.appendChild(row);s.appendChild(make('div',{class:'dm-note'},'Keys: 1–8 camera, C save, V restore, F reset, R rotate, S PNG'));

  document.body.appendChild(panel);captureOriginalRanges();
  gd.on('plotly_restyle',()=>setTimeout(rebuildLayers,20));gd.on('plotly_legendclick',()=>setTimeout(rebuildLayers,80));gd.on('plotly_legenddoubleclick',()=>setTimeout(rebuildLayers,80));
  document.addEventListener('keydown',function(e){if(e.target&&['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName))return;const k=e.key.toLowerCase();if('12345678'.includes(k)){setCamera(cameras[parseInt(k)-1]);e.preventDefault();}else if(k==='c'){saveCamera();e.preventDefault();}else if(k==='v'){restoreCamera();e.preventDefault();}else if(k==='f'){setCamera(cameras[0]);e.preventDefault();}else if(k==='r'){toggleRotation();e.preventDefault();}else if(k==='s'){Plotly.downloadImage(gd,{format:'png',scale:screenshotScale,filename:'distance_mapping_3d'});e.preventDefault();}});

__SYNC_CODE__
})();
</script>
'''
    script = script.replace("__CAMERAS__", cameras_json)
    script = script.replace("__SCREENSHOT_SCALE__", str(SCREENSHOT_SCALE))
    script = script.replace("__SYNC_CODE__", sync_code)
    return html.replace("</body>", script + "</body>")

def save_html(fig: go.Figure, path: Path, screenshot_name: str, sync_scenes=False):
    html = pio.to_html(
        fig,
        include_plotlyjs=True,
        full_html=True,
        config=common_config(screenshot_name),
    )
    html = inject_browser_controls(html, sync_scenes=sync_scenes)
    path.write_text(html, encoding="utf-8")


# -----------------------------------------------------------------------------
# FIGURES
# -----------------------------------------------------------------------------


def make_anatomy_figure(ds: DistanceMappingDataset, camera):
    fig = go.Figure()
    fig.add_trace(baseline_mesh_trace(ds, opacity=0.98, visible=True))
    fig.add_trace(target_mesh_trace(ds, opacity=0.30, visible=True))
    if ds.raw_path is not None:
        raw = raw_tpm_trace(ds)
        if raw is not None:
            fig.add_trace(raw)
    fig.add_trace(bounding_box_trace(ds))
    fig.add_trace(scale_bar_trace(ds))
    fig.update_layout(
        title=dict(text=f"3D vascular anatomy<br><sup>{dimensions_subtitle(ds)}</sup>", x=0.5, xanchor="center"),
        scene=scene_layout(ds, camera),
        width=FIGURE_WIDTH, height=FIGURE_HEIGHT,
        margin=dict(l=0, r=0, b=0, t=122),
        legend=dict(x=0.01, y=0.01, xanchor="left", yanchor="bottom"),
        updatemenus=[camera_menu("scene")],
    )
    return fig


def make_scalar_figure(ds: DistanceMappingDataset, field: np.ndarray, metric: str, title: str, subtitle: str, camera):
    fig = go.Figure()
    fig.add_trace(scalar_surface_trace(ds, field, metric, title))
    fig.add_trace(field_cloud_trace(ds, field, metric, "Coarse registration field", visible="legendonly"))
    add_context_traces(fig, ds, include_target=True, include_raw=True)
    fig.update_layout(
        title=dict(text=f"{title}<br><sup>{subtitle}<br>{dimensions_subtitle(ds)}</sup>", x=0.5, xanchor="center"),
        scene=scene_layout(ds, camera),
        width=FIGURE_WIDTH, height=FIGURE_HEIGHT,
        margin=dict(l=0, r=25, b=0, t=140),
        legend=dict(x=0.01, y=0.01, xanchor="left", yanchor="bottom"),
        updatemenus=[camera_menu("scene")],
    )
    return fig


def make_direction_figure(ds: DistanceMappingDataset, camera):
    fig = go.Figure()
    base = baseline_mesh_trace(ds, opacity=0.25, visible=True)
    base.color = "rgb(150,150,150)"
    fig.add_trace(base)
    fig.add_trace(cone_trace(ds))
    add_context_traces(fig, ds, include_target=True, include_raw=True)
    fig.update_layout(
        title=dict(
            text=(
                "Residual non-rigid displacement direction"
                "<br><sup>Cone orientation = direction; cone colour = displacement magnitude"
                f"<br>{dimensions_subtitle(ds)}</sup>"
            ), x=0.5, xanchor="center"
        ),
        scene=scene_layout(ds, camera),
        width=FIGURE_WIDTH, height=FIGURE_HEIGHT,
        margin=dict(l=0, r=25, b=0, t=140),
        legend=dict(x=0.01, y=0.01, xanchor="left", yanchor="bottom"),
        updatemenus=[camera_menu("scene")],
    )
    return fig


def make_deformation_demo(ds: DistanceMappingDataset, camera):
    fig = go.Figure()
    base = baseline_mesh_trace(ds, opacity=0.52, visible=True, name="Baseline / fixed vessels")
    base.color = "rgb(175,175,175)"
    fig.add_trace(base)
    fig.add_trace(target_mesh_trace(ds, opacity=0.32, visible=True))
    fig.add_trace(cone_trace(ds))
    if ds.raw_path is not None:
        raw = raw_tpm_trace(ds)
        if raw is not None:
            fig.add_trace(raw)
    fig.add_trace(bounding_box_trace(ds))
    fig.add_trace(scale_bar_trace(ds))
    fig.update_layout(
        title=dict(
            text=(
                "Deformation demonstration"
                "<br><sup>Baseline vessels + user-selected target + residual non-rigid displacement vectors"
                f"<br>{dimensions_subtitle(ds)}</sup>"
            ), x=0.5, xanchor="center"
        ),
        scene=scene_layout(ds, camera),
        width=FIGURE_WIDTH, height=FIGURE_HEIGHT,
        margin=dict(l=0, r=25, b=0, t=140),
        legend=dict(x=0.01, y=0.01, xanchor="left", yanchor="bottom"),
        updatemenus=[camera_menu("scene")],
    )
    return fig


def _trace_copy(trace, scene_name):
    cls = type(trace)
    copy = cls(**trace.to_plotly_json())
    copy.scene = scene_name
    return copy


def make_displacement_comparison(ds: DistanceMappingDataset, camera):
    mag = ds.magnitude()
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=("Magnitude on vessel surface", "Direction vectors"),
        horizontal_spacing=0.02,
    )
    surf = scalar_surface_trace(ds, mag, "displacement", "Residual displacement magnitude")
    surf.colorbar.x = 0.455
    surf.colorbar.len = 0.60
    fig.add_trace(surf, row=1, col=1)
    base = baseline_mesh_trace(ds, opacity=0.22, visible=True)
    fig.add_trace(_trace_copy(base, "scene2"), row=1, col=2)
    cones = cone_trace(ds, scene="scene2")
    cones.colorbar.x = 1.01
    cones.colorbar.len = 0.60
    fig.add_trace(cones, row=1, col=2)
    for scene_name, col in [("scene", 1), ("scene2", 2)]:
        fig.add_trace(_trace_copy(bounding_box_trace(ds), scene_name), row=1, col=col)
        fig.add_trace(_trace_copy(scale_bar_trace(ds), scene_name), row=1, col=col)
    fig.update_layout(
        title=dict(text=f"Residual non-rigid displacement<br><sup>{dimensions_subtitle(ds)}</sup>", x=0.5, xanchor="center"),
        scene=scene_layout(ds, camera), scene2=scene_layout(ds, camera),
        width=1500, height=870,
        margin=dict(l=0, r=35, b=0, t=105),
        showlegend=False,
    )
    return fig


def make_jacobian_comparison(ds: DistanceMappingDataset, camera):
    raw = ds.jacobian()
    smooth = ds.smoothed_jacobian()
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=("Raw Jacobian", f"Gaussian-smoothed Jacobian, sigma={ds.jac_sigma_um:g} um"),
        horizontal_spacing=0.02,
    )
    left = scalar_surface_trace(ds, raw, "jacobian", "Raw Jacobian")
    right = scalar_surface_trace(ds, smooth, "jacobian", "Smoothed Jacobian")
    # Force identical limits across both panels.
    allv = np.concatenate([raw[np.isfinite(raw)].ravel(), smooth[np.isfinite(smooth)].ravel()])
    cmin, cmax = metric_limits(allv, "jacobian")
    left.cmin = cmin; left.cmax = cmax; left.cmid = 1.0
    right.cmin = cmin; right.cmax = cmax; right.cmid = 1.0
    left.colorbar.x = 0.455; left.colorbar.len = 0.60
    right.colorbar.x = 1.01; right.colorbar.len = 0.60
    fig.add_trace(left, row=1, col=1)
    fig.add_trace(right, row=1, col=2)
    for scene_name, col in [("scene", 1), ("scene2", 2)]:
        fig.add_trace(_trace_copy(bounding_box_trace(ds), scene_name), row=1, col=col)
        fig.add_trace(_trace_copy(scale_bar_trace(ds), scene_name), row=1, col=col)
    fig.update_layout(
        title=dict(
            text=(
                "Local volume change from the deformation field"
                "<br><sup>Blue: J&lt;1 compression | white: J=1 | red: J&gt;1 expansion"
                f"<br>{dimensions_subtitle(ds)}</sup>"
            ), x=0.5, xanchor="center"
        ),
        scene=scene_layout(ds, camera), scene2=scene_layout(ds, camera),
        width=1500, height=870,
        margin=dict(l=0, r=35, b=0, t=118),
        showlegend=False,
    )
    return fig


# -----------------------------------------------------------------------------
# OPTIONAL VIDEO
# -----------------------------------------------------------------------------


def export_360_mp4(fig: go.Figure, path: Path, frames=90, fps=30):
    """Export a rotating Plotly scene to MP4.

    Uses Plotly/Kaleido to render PNG frames and explicitly forces ImageIO's
    FFmpeg writer for the movie. This avoids ImageIO accidentally selecting a
    TIFF writer for an MP4 path on some Windows/network-drive installations.
    """
    if imageio is None:
        warnings.warn("Video skipped: install imageio and imageio-ffmpeg.")
        return False

    try:
        from io import BytesIO
        from PIL import Image
    except Exception:
        warnings.warn("Video skipped: install Pillow with: pip install pillow")
        return False

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # Force the FFmpeg backend instead of relying on ImageIO plugin guessing.
        writer = imageio.get_writer(
            str(path),
            format="FFMPEG",
            mode="I",
            fps=int(fps),
            codec="libx264",
            quality=8,
            macro_block_size=None,
        )
    except Exception as exc:
        warnings.warn(
            "Could not open the FFmpeg MP4 writer. Install/repair imageio-ffmpeg with: "
            "pip install -U imageio imageio-ffmpeg. "
            f"Original error: {exc}"
        )
        return False

    original_camera = fig.layout.scene.camera

    try:
        for i in range(int(frames)):
            theta = 2 * math.pi * i / float(frames)
            camera = dict(
                eye=dict(
                    x=2.0 * math.cos(theta),
                    y=2.0 * math.sin(theta),
                    z=1.15,
                ),
                up=dict(x=0, y=0, z=1),
            )
            fig.update_layout(scene_camera=camera)

            # Kaleido returns encoded PNG bytes. Decode them explicitly as PNG
            # instead of asking ImageIO to infer the byte format.
            png_bytes = fig.to_image(
                format="png",
                width=1100,
                height=850,
                scale=1,
            )
            frame = np.asarray(Image.open(BytesIO(png_bytes)).convert("RGB"))
            writer.append_data(frame)

        writer.close()
        fig.update_layout(scene_camera=original_camera)
        return True

    except Exception as exc:
        try:
            writer.close()
        except Exception:
            pass
        try:
            fig.update_layout(scene_camera=original_camera)
        except Exception:
            pass

        warnings.warn(
            "360 MP4 export failed. Plotly frame rendering requires Kaleido and a "
            "compatible Chrome/Chromium installation, while MP4 encoding requires "
            "imageio-ffmpeg. "
            f"Original error: {exc}"
        )
        return False


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Interactive 3D viewer for distance-mapping registration outputs.")
    parser.add_argument("--folder", default=None, help="Optional registration output folder to pre-fill in the dialog.")
    args = parser.parse_args()

    print(f"INTERACTIVE DISTANCE-MAPPING 3D VIEWER - VERSION {VERSION}")
    settings = open_start_dialog(args.folder)
    configure_render_profile(settings.get("render_profile", "Safe (recommended)"))

    ds = DistanceMappingDataset(
        reg_folder=settings["reg_folder"],
        baseline_path=settings["baseline_seg"],
        target_path=settings["target_seg"],
        raw_path=settings["raw_tpm"],
        spacing_zyx=settings["spacing_zyx"],
        grid_step=settings["grid_step"],
        vessel_label=settings["vessel_label"],
        axis_order=settings["axis_order"],
        support_radius_um=settings["support_radius_um"],
        jac_sigma_um=settings["jac_sigma_um"],
        scale_bar_um=settings["scale_bar_um"],
        raw_opacity=settings["raw_opacity"],
    )

    print("\nDetected registration outputs:\n" + ds.outputs.report())
    ds.validate()
    print("\nGeometry:\n" + ds.info_text())

    camera = load_camera_json(settings["camera_json"])

    out_dir = ds.reg_folder / "interactive_distance_mapping_v5_8"
    out_dir.mkdir(parents=True, exist_ok=True)

    mag = ds.magnitude()
    jac = ds.jacobian()
    jac_smooth = ds.smoothed_jacobian()

    # Build and save one figure at a time. V5.2 kept all eight large Plotly
    # figures alive simultaneously, which multiplied mesh memory usage.
    figure_jobs = [
        ("01_Anatomy_3D.html", lambda: make_anatomy_figure(ds, camera), False),
        ("02_Displacement_Magnitude_3D.html", lambda: make_scalar_figure(
            ds, mag, "displacement",
            "Residual non-rigid displacement magnitude",
            "Vessel surface colour is sampled from the native coarse distance-registration field",
            camera,
        ), False),
        ("03_Displacement_Direction_3D.html", lambda: make_direction_figure(ds, camera), False),
        ("04_Jacobian_Raw_3D.html", lambda: make_scalar_figure(
            ds, jac, "jacobian",
            "Raw Jacobian determinant",
            "J < 1 compression | J = 1 no local volume change | J > 1 expansion",
            camera,
        ), False),
        ("05_Jacobian_Smoothed_3D.html", lambda: make_scalar_figure(
            ds, jac_smooth, "jacobian",
            f"Smoothed Jacobian determinant, sigma={ds.jac_sigma_um:g} um",
            "Gaussian smoothing is performed in physical units on the native registration grid",
            camera,
        ), False),
        ("06_Deformation_Demo_3D.html", lambda: make_deformation_demo(ds, camera), False),
        ("07_Displacement_Comparison.html", lambda: make_displacement_comparison(ds, camera), True),
        ("08_Jacobian_Comparison.html", lambda: make_jacobian_comparison(ds, camera), True),
    ]

    print("\nCreating interactive HTML files sequentially:")
    first = None
    for name, builder, sync in figure_jobs:
        print(f"  building {name} ...")
        fig = builder()
        path = out_dir / name
        save_html(fig, path, path.stem, sync_scenes=sync)
        print(f"    saved {path} ({path.stat().st_size / (1024**2):.1f} MB)")
        if first is None:
            first = path
        if settings["make_video"] and name == "06_Deformation_Demo_3D.html":
            video_path = out_dir / "09_Deformation_Demo_360.mp4"
            print(f"\nRendering optional video: {video_path}")
            ok = export_360_mp4(fig, video_path)
            print("  video complete" if ok else "  video skipped/failed; see warning above")
        del fig
        gc.collect()

    readme = f"""INTERACTIVE DISTANCE-MAPPING 3D VIEWER V{VERSION}

INPUT
Registration folder: {ds.reg_folder}
Baseline segmentation: {ds.baseline_path}
Target segmentation: {ds.target_path}
Raw TPM: {ds.raw_path or 'none'}
Rendering profile: {settings.get("render_profile", "Safe (recommended)")}
Mesh step: {MESH_STEP}
Field points max: {MAX_FIELD_POINTS}
Vector points max: {MAX_CONE_POINTS}
Raw TPM points max: {MAX_RAW_POINTS}

GEOMETRY
{ds.info_text()}

DETECTED OUTPUTS
{ds.outputs.report()}

IMPORTANT
The vessel mesh stays at full segmentation resolution.
The displacement and Jacobian maps stay at their native registration grid.
Surface colours are interpolated in physical space from the coarse field.
Displacement values remain in micrometres and are not rescaled by grid_step.

STRUCTURAL VISIBILITY CONTROLS
Inside each 3D HTML, choose X, Y or Z and display Full volume, First 50%, Middle 50%, Last 50%, or a thin middle 25% slab.
This changes display clipping only and does not modify the registration data.

HTML CONTROLS
Left drag: rotate
Mouse wheel: zoom
Right drag / shift-drag: pan
Legend: show/hide target, raw TPM, or coarse field
Plotly camera icon: export PNG

Keyboard
1 Oblique A
2 Top / XY
3 Front / XZ
4 Side / YZ
5 Oblique B
6 Opposite
7 Low oblique
8 High oblique
C Save camera to browser and download camera_state.json
V Restore saved camera
F Default oblique
R Auto-rotate
S Export PNG

To make all figures start at an exact camera:
1. Open any HTML and position the camera.
2. Press C to download camera_state.json.
3. Re-run this script and select that JSON in the startup dialog.
"""
    (out_dir / "00_VIEWER_README.txt").write_text(readme, encoding="utf-8")

    print("\nDone.")
    print("Open the HTML files in Chrome or Edge.")
    print("Keyboard: 1-8 camera | C save camera | V restore | F reset | R rotate | S PNG")

    if first is not None:
        try:
            webbrowser.open(first.resolve().as_uri())
        except Exception:
            pass


# -----------------------------------------------------------------------------
# V5.4 EXTENSION: 2D WARPED GRID / WRINKLING FIGURE
# -----------------------------------------------------------------------------

VERSION = "5.4-memory-warped-grid"

from plotly.colors import sample_colorscale, get_colorscale
from skimage.measure import find_contours


def save_plain_html(fig: go.Figure, path: Path, screenshot_name: str):
    html = pio.to_html(
        fig,
        include_plotlyjs=True,
        full_html=True,
        config=common_config(screenshot_name),
    )
    path.write_text(html, encoding="utf-8")


def _plane_specs(ds: DistanceMappingDataset, plane: str):
    plane = plane.upper()
    fz, fy, fx = ds.field_spacing_zyx
    sz, sy, sx = ds.spacing_zyx
    field_shape = ds.expected_field_shape()
    full_shape = ds.baseline_mask.shape
    if plane == "XY":
        return dict(
            plane="XY", normal_axis=0, normal_spacing=fz,
            field_shape2d=(field_shape[1], field_shape[2]),
            field_spacing2d=(fy, fx),
            full_shape2d=(full_shape[1], full_shape[2]),
            full_spacing2d=(sy, sx),
            x_label="X (um)", y_label="Y (um)",
        )
    if plane == "XZ":
        return dict(
            plane="XZ", normal_axis=1, normal_spacing=fy,
            field_shape2d=(field_shape[0], field_shape[2]),
            field_spacing2d=(fz, fx),
            full_shape2d=(full_shape[0], full_shape[2]),
            full_spacing2d=(sz, sx),
            x_label="X (um)", y_label="Z (um)",
        )
    if plane == "YZ":
        return dict(
            plane="YZ", normal_axis=2, normal_spacing=fx,
            field_shape2d=(field_shape[0], field_shape[1]),
            field_spacing2d=(fz, fy),
            full_shape2d=(full_shape[0], full_shape[1]),
            full_spacing2d=(sz, sy),
            x_label="Y (um)", y_label="Z (um)",
        )
    raise ValueError(f"Unsupported warped-grid plane: {plane}")


def _resolve_slice_range(length: int, spacing_um: float, center_index: Optional[int], slab_um: float):
    if center_index is None:
        center = length // 2
    else:
        center = max(0, min(length - 1, int(center_index)))
    if slab_um is None or slab_um <= 0:
        count = 1
    else:
        count = max(1, int(round(float(slab_um) / float(spacing_um))))
    start = max(0, center - count // 2)
    end = min(length, start + count)
    start = max(0, end - count)
    return start, end, center


def _project_plane_field(arr: np.ndarray, plane: str, start: int, end: int) -> np.ndarray:
    plane = plane.upper()
    if plane == "XY":
        return np.nanmean(arr[start:end, :, :], axis=0)
    if plane == "XZ":
        return np.nanmean(arr[:, start:end, :], axis=1)
    if plane == "YZ":
        return np.nanmean(arr[:, :, start:end], axis=2)
    raise ValueError(plane)


def _project_plane_mask(mask: np.ndarray, plane: str, start: int, end: int) -> np.ndarray:
    plane = plane.upper()
    if plane == "XY":
        return np.max(mask[start:end, :, :].astype(np.uint8), axis=0)
    if plane == "XZ":
        return np.max(mask[:, start:end, :].astype(np.uint8), axis=1)
    if plane == "YZ":
        return np.max(mask[:, :, start:end].astype(np.uint8), axis=2)
    raise ValueError(plane)


def _project_plane_raw(arr: np.ndarray, plane: str, start: int, end: int) -> np.ndarray:
    plane = plane.upper()
    if plane == "XY":
        return np.nanmean(arr[start:end, :, :], axis=0)
    if plane == "XZ":
        return np.nanmean(arr[:, start:end, :], axis=1)
    if plane == "YZ":
        return np.nanmean(arr[:, :, start:end], axis=2)
    raise ValueError(plane)


def _extract_warped_plane(ds: DistanceMappingDataset, metric: str, plane: str, center_index: Optional[int], slab_um: float):
    plane = plane.upper()
    spec = _plane_specs(ds, plane)
    field_shape = ds.expected_field_shape()
    start, end, center = _resolve_slice_range(field_shape[spec["normal_axis"]], spec["normal_spacing"], center_index, slab_um)

    dx, dy, dz = ds.components()
    if metric == "jacobian":
        scalar = ds.smoothed_jacobian()
        metric_kind = "jacobian"
        metric_title = f"Smoothed Jacobian (sigma={ds.jac_sigma_um:g} um)"
    else:
        scalar = ds.magnitude()
        metric_kind = "displacement"
        metric_title = "Residual displacement magnitude"

    scalar2d = _project_plane_field(scalar, plane, start, end)
    if plane == "XY":
        u2d = _project_plane_field(dx, plane, start, end)
        v2d = _project_plane_field(dy, plane, start, end)
    elif plane == "XZ":
        u2d = _project_plane_field(dx, plane, start, end)
        v2d = _project_plane_field(dz, plane, start, end)
    else:  # YZ
        u2d = _project_plane_field(dy, plane, start, end)
        v2d = _project_plane_field(dz, plane, start, end)

    g = int(ds.grid_step)
    full_start = start * g
    full_end = min(ds.baseline_mask.shape[spec["normal_axis"]], end * g)
    if full_end <= full_start:
        full_end = min(ds.baseline_mask.shape[spec["normal_axis"]], full_start + 1)

    mask2d = _project_plane_mask(ds.baseline_mask, plane, full_start, full_end)
    raw2d = None
    if ds.raw_path is not None:
        raw = np.asarray(ds.raw, dtype=np.float32)
        raw2d = _project_plane_raw(raw, plane, full_start, full_end)
        del raw
        gc.collect()

    return dict(
        plane=plane,
        metric_kind=metric_kind,
        metric_title=metric_title,
        scalar2d=np.asarray(scalar2d, dtype=np.float32),
        u2d=np.asarray(u2d, dtype=np.float32),
        v2d=np.asarray(v2d, dtype=np.float32),
        mask2d=np.asarray(mask2d, dtype=np.uint8),
        raw2d=None if raw2d is None else np.asarray(raw2d, dtype=np.float32),
        start=start, end=end, center=center,
        field_spacing2d=spec["field_spacing2d"],
        full_spacing2d=spec["full_spacing2d"],
        x_label=spec["x_label"], y_label=spec["y_label"],
    )


def _grid_axis(max_extent: float, spacing_um: float) -> np.ndarray:
    if spacing_um <= 0:
        raise ValueError("Grid spacing must be positive.")
    vals = np.arange(0.0, float(max_extent) + 1e-9, float(spacing_um), dtype=np.float32)
    if len(vals) == 0 or vals[-1] < max_extent:
        vals = np.append(vals, float(max_extent)).astype(np.float32)
    if len(vals) == 1:
        vals = np.array([0.0, float(max_extent)], dtype=np.float32)
    return vals


def _sample_grid_from_plane(field2d: np.ndarray, X: np.ndarray, Y: np.ndarray, spacing2d_yx: Tuple[float, float]) -> np.ndarray:
    sy, sx = spacing2d_yx
    coords = np.vstack([Y.ravel() / float(sy), X.ravel() / float(sx)])
    sampled = ndi.map_coordinates(np.asarray(field2d, dtype=np.float32), coords, order=1, mode="nearest")
    return sampled.reshape(X.shape).astype(np.float32)


def _colors_from_values(values: np.ndarray, colorscale, cmin: float, cmax: float):
    denom = max(float(cmax) - float(cmin), 1e-12)
    norm = np.clip((values - float(cmin)) / denom, 0.0, 1.0)
    return sample_colorscale(get_colorscale(colorscale) if isinstance(colorscale, str) else colorscale, norm.tolist())


def _add_segmented_warped_grid(fig: go.Figure, X: np.ndarray, Y: np.ndarray, S: np.ndarray, colorscale, cmin: float, cmax: float):
    ny, nx = X.shape
    first = True
    # rows
    for j in range(ny):
        for i in range(nx - 1):
            val = float(0.5 * (S[j, i] + S[j, i + 1]))
            color = _colors_from_values(np.array([val], dtype=np.float32), colorscale, cmin, cmax)[0]
            fig.add_trace(go.Scatter(
                x=[float(X[j, i]), float(X[j, i + 1])],
                y=[float(Y[j, i]), float(Y[j, i + 1])],
                mode="lines",
                line=dict(color=color, width=1.5),
                name="Warped grid",
                legendgroup="warped_grid",
                showlegend=first,
                hovertemplate=f"Warped grid<br>Value: {val:.4f}<extra></extra>",
            ))
            first = False
    # columns
    for i in range(nx):
        for j in range(ny - 1):
            val = float(0.5 * (S[j, i] + S[j + 1, i]))
            color = _colors_from_values(np.array([val], dtype=np.float32), colorscale, cmin, cmax)[0]
            fig.add_trace(go.Scatter(
                x=[float(X[j, i]), float(X[j + 1, i])],
                y=[float(Y[j, i]), float(Y[j + 1, i])],
                mode="lines",
                line=dict(color=color, width=1.5),
                name="Warped grid",
                legendgroup="warped_grid",
                showlegend=False,
                hovertemplate=f"Warped grid<br>Value: {val:.4f}<extra></extra>",
            ))


def _add_unwarped_grid(fig: go.Figure, X: np.ndarray, Y: np.ndarray):
    xrow, yrow = [], []
    for j in range(X.shape[0]):
        xrow.extend(X[j, :].tolist() + [None])
        yrow.extend(Y[j, :].tolist() + [None])
    fig.add_trace(go.Scatter(
        x=xrow, y=yrow, mode="lines",
        line=dict(color="rgba(80,80,80,0.45)", width=1.0, dash="dot"),
        name="Reference grid", hoverinfo="skip",
    ))
    xcol, ycol = [], []
    for i in range(X.shape[1]):
        xcol.extend(X[:, i].tolist() + [None])
        ycol.extend(Y[:, i].tolist() + [None])
    fig.add_trace(go.Scatter(
        x=xcol, y=ycol, mode="lines",
        line=dict(color="rgba(80,80,80,0.45)", width=1.0, dash="dot"),
        name="Reference grid", hoverinfo="skip", showlegend=False,
    ))


def _add_mask_contours(fig: go.Figure, mask2d: np.ndarray, spacing2d_yx: Tuple[float, float]):
    sy, sx = spacing2d_yx
    try:
        contours = find_contours(mask2d.astype(float), level=0.5)
    except Exception:
        contours = []
    first = True
    for contour in contours[:500]:
        y = contour[:, 0] * float(sy)
        x = contour[:, 1] * float(sx)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines",
            line=dict(color="rgba(20,20,20,0.55)", width=1.0),
            name="Vessel outlines", legendgroup="vessel_outline",
            showlegend=first, hoverinfo="skip",
        ))
        first = False


def make_warped_grid_figure(
    ds: DistanceMappingDataset,
    plane: str = "XY",
    center_index: Optional[int] = None,
    slab_um: float = 0.0,
    grid_spacing_um: float = 25.0,
    warp_scale: float = 3.0,
    metric: str = "displacement",
    context: str = "Baseline mask",
):
    info = _extract_warped_plane(ds, metric=metric, plane=plane, center_index=center_index, slab_um=slab_um)
    scalar2d = info["scalar2d"]
    u2d = info["u2d"]
    v2d = info["v2d"]
    mask2d = info["mask2d"]
    raw2d = info["raw2d"]
    fy, fx = info["field_spacing2d"]
    full_y_spacing, full_x_spacing = info["full_spacing2d"]
    extent_x = scalar2d.shape[1] * float(fx)
    extent_y = scalar2d.shape[0] * float(fy)

    X_nodes = _grid_axis(extent_x, grid_spacing_um)
    Y_nodes = _grid_axis(extent_y, grid_spacing_um)
    X0, Y0 = np.meshgrid(X_nodes, Y_nodes)

    U = _sample_grid_from_plane(u2d, X0, Y0, (fy, fx))
    V = _sample_grid_from_plane(v2d, X0, Y0, (fy, fx))
    S_nodes = _sample_grid_from_plane(scalar2d, X0, Y0, (fy, fx))
    Xw = X0 + float(warp_scale) * U
    Yw = Y0 + float(warp_scale) * V

    if info["metric_kind"] == "jacobian":
        cmin, cmax = metric_limits(scalar2d, "jacobian")
        colorscale = "RdBu_r"
        colorbar_title = "Jacobian J"
    else:
        cmin, cmax = metric_limits(scalar2d, "displacement")
        colorscale = "Viridis"
        colorbar_title = "Displacement (um)"

    fig = go.Figure()

    # Quantitative plane background
    x_field = np.arange(scalar2d.shape[1], dtype=np.float32) * float(fx)
    y_field = np.arange(scalar2d.shape[0], dtype=np.float32) * float(fy)
    hm_kwargs = dict(
        z=scalar2d, x=x_field, y=y_field,
        colorscale=colorscale, zmin=cmin, zmax=cmax,
        colorbar=dict(title=colorbar_title, thickness=18, len=0.78),
        opacity=0.72,
        hovertemplate=(f"{info['metric_title']}<br>{info['x_label']}: %{{x:.1f}} um<br>{info['y_label']}: %{{y:.1f}} um<br>Value: %{{z:.4f}}<extra></extra>"),
        name=info["metric_title"],
    )
    if info["metric_kind"] == "jacobian":
        hm_kwargs["zmid"] = 1.0
    fig.add_trace(go.Heatmap(**hm_kwargs))

    context_norm = str(context).strip().lower()
    if context_norm.startswith("raw") and raw2d is not None:
        vals = raw2d[np.isfinite(raw2d)]
        if vals.size:
            lo = float(np.nanpercentile(vals, 5.0))
            hi = float(np.nanpercentile(vals, 99.0))
        else:
            lo, hi = 0.0, 1.0
        x_raw = np.arange(raw2d.shape[1], dtype=np.float32) * float(full_x_spacing)
        y_raw = np.arange(raw2d.shape[0], dtype=np.float32) * float(full_y_spacing)
        fig.add_trace(go.Heatmap(
            z=raw2d, x=x_raw, y=y_raw,
            colorscale="Gray", reversescale=True,
            zmin=lo, zmax=hi, showscale=False,
            opacity=0.24, name="Raw TPM context",
            hoverinfo="skip",
        ))
    elif context_norm.startswith("baseline"):
        _add_mask_contours(fig, mask2d, (full_y_spacing, full_x_spacing))

    _add_unwarped_grid(fig, X0, Y0)
    _add_segmented_warped_grid(fig, Xw, Yw, S_nodes, colorscale, cmin, cmax)

    annotation_text = (
        f"Conceptual material grid warped by the estimated deformation field | "
        f"Plane {plane.upper()} | field-slice center {info['center']} | "
        f"slab {slab_um:g} um | grid spacing {grid_spacing_um:g} um | warp exaggeration x{warp_scale:g}"
    )
    if info["metric_kind"] == "displacement":
        annotation_text += " | colours show residual displacement magnitude"
    else:
        annotation_text += " | colours show smoothed Jacobian"

    fig.update_layout(
        title=dict(
            text=(
                f"Warped reference grid coloured by {info['metric_title'].lower()}"
                f"<br><sup>{annotation_text}</sup>"
            ),
            x=0.5, xanchor="center",
        ),
        width=1200,
        height=920,
        margin=dict(l=70, r=40, b=70, t=115),
        template="plotly_white",
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(title=info["x_label"], scaleanchor="y", scaleratio=1, zeroline=False),
        yaxis=dict(title=info["y_label"], zeroline=False),
        legend=dict(x=0.01, y=0.99, xanchor="left", yanchor="top"),
    )
    return fig


def open_start_dialog(cli_folder: Optional[str] = None):
    """Extended startup form with warped-grid settings."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except Exception as exc:
        raise SystemExit(f"Tkinter is required for the startup dialog: {exc}")

    root = tk.Tk()
    root.title("Distance-Mapping 3D Viewer V5.4")
    root.attributes("-topmost", True)
    root.resizable(True, False)

    vars_ = {
        "reg_folder": tk.StringVar(value=cli_folder or ""),
        "baseline_seg": tk.StringVar(),
        "target_seg": tk.StringVar(),
        "raw_tpm": tk.StringVar(),
        "spacing_z": tk.StringVar(value="1.0"),
        "spacing_y": tk.StringVar(value="1.0"),
        "spacing_x": tk.StringVar(value="1.0"),
        "grid_step": tk.StringVar(value="2"),
        "vessel_label": tk.StringVar(value="1"),
        "axis_order": tk.StringVar(value="ZYX"),
        "support_radius": tk.StringVar(value=str(DEFAULT_FIELD_SUPPORT_RADIUS_UM)),
        "jac_sigma": tk.StringVar(value=str(DEFAULT_JACOBIAN_SIGMA_UM)),
        "scale_bar": tk.StringVar(value=str(DEFAULT_SCALE_BAR_UM)),
        "raw_opacity": tk.StringVar(value=str(RAW_POINT_OPACITY)),
        "render_profile": tk.StringVar(value="Safe (recommended)"),
        "make_video": tk.BooleanVar(value=False),
        "camera_json": tk.StringVar(),
        "warped_plane": tk.StringVar(value="XY"),
        "warped_slice": tk.StringVar(value=""),
        "warped_slab": tk.StringVar(value="0"),
        "warped_grid_spacing": tk.StringVar(value="25"),
        "warped_warp_scale": tk.StringVar(value="3"),
        "warped_metric": tk.StringVar(value="displacement"),
        "warped_context": tk.StringVar(value="Baseline mask"),
    }

    result = {}

    def choose_folder(var):
        p = filedialog.askdirectory(parent=root)
        if p:
            var.set(p)

    def choose_volume(var, infer_spacing=False):
        p = filedialog.askopenfilename(
            parent=root,
            filetypes=[
                ("3D volumes", "*.tif *.tiff *.nii *.nii.gz *.npy *.npz"),
                ("All files", "*.*"),
            ],
        )
        if p:
            var.set(p)
            if infer_spacing:
                inferred = _infer_isotropic_spacing_from_filename(Path(p))
                if inferred is not None:
                    vars_["spacing_z"].set(str(inferred))
                    vars_["spacing_y"].set(str(inferred))
                    vars_["spacing_x"].set(str(inferred))
                vars_["axis_order"].set(_read_tiff_axes_hint(Path(p)))

    def choose_camera():
        p = filedialog.askopenfilename(parent=root, filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if p:
            vars_["camera_json"].set(p)

    row = 0
    tk.Label(root, text="Registration output folder").grid(row=row, column=0, sticky="w", padx=8, pady=5)
    tk.Entry(root, textvariable=vars_["reg_folder"], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text="Browse", command=lambda: choose_folder(vars_["reg_folder"])).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text="Baseline segmented volume").grid(row=row, column=0, sticky="w", padx=8, pady=5)
    tk.Entry(root, textvariable=vars_["baseline_seg"], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text="Browse", command=lambda: choose_volume(vars_["baseline_seg"], True)).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text="Target segmented volume").grid(row=row, column=0, sticky="w", padx=8, pady=5)
    tk.Entry(root, textvariable=vars_["target_seg"], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text="Browse", command=lambda: choose_volume(vars_["target_seg"], False)).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text="Raw baseline TPM, optional").grid(row=row, column=0, sticky="w", padx=8, pady=5)
    tk.Entry(root, textvariable=vars_["raw_tpm"], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text="Browse", command=lambda: choose_volume(vars_["raw_tpm"], False)).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text="Optional camera JSON").grid(row=row, column=0, sticky="w", padx=8, pady=5)
    tk.Entry(root, textvariable=vars_["camera_json"], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text="Browse", command=choose_camera).grid(row=row, column=2, padx=8)

    row += 1
    frame = tk.LabelFrame(root, text="Physical geometry")
    frame.grid(row=row, column=0, columnspan=3, sticky="ew", padx=8, pady=8)
    labels = [
        ("Z um/voxel", "spacing_z"),
        ("Y um/voxel", "spacing_y"),
        ("X um/voxel", "spacing_x"),
        ("Registration grid step", "grid_step"),
        ("Vessel label", "vessel_label"),
        ("Axis order", "axis_order"),
    ]
    for i, (lab, key) in enumerate(labels):
        tk.Label(frame, text=lab).grid(row=0, column=i * 2, sticky="e", padx=4, pady=5)
        tk.Entry(frame, textvariable=vars_[key], width=9).grid(row=0, column=i * 2 + 1, padx=4, pady=5)

    row += 1
    frame2 = tk.LabelFrame(root, text="3D visualization")
    frame2.grid(row=row, column=0, columnspan=3, sticky="ew", padx=8, pady=8)
    labels2 = [
        ("Field support radius um", "support_radius"),
        ("Jacobian smooth sigma um", "jac_sigma"),
        ("Scale bar um", "scale_bar"),
        ("Raw TPM opacity", "raw_opacity"),
    ]
    for i, (lab, key) in enumerate(labels2):
        tk.Label(frame2, text=lab).grid(row=0, column=i * 2, sticky="e", padx=4, pady=5)
        tk.Entry(frame2, textvariable=vars_[key], width=10).grid(row=0, column=i * 2 + 1, padx=4, pady=5)
    tk.Checkbutton(frame2, text="Also render 360 degree MP4", variable=vars_["make_video"]).grid(
        row=1, column=0, columnspan=4, sticky="w", padx=4, pady=4
    )
    tk.Label(frame2, text="Rendering quality").grid(row=1, column=4, sticky="e", padx=4, pady=4)
    tk.OptionMenu(frame2, vars_["render_profile"], *RENDER_PROFILES.keys()).grid(
        row=1, column=5, columnspan=2, sticky="w", padx=4, pady=4
    )

    row += 1
    frame3 = tk.LabelFrame(root, text="Warped-grid wrinkling figure")
    frame3.grid(row=row, column=0, columnspan=3, sticky="ew", padx=8, pady=8)
    tk.Label(frame3, text="Plane").grid(row=0, column=0, sticky="e", padx=4, pady=5)
    tk.OptionMenu(frame3, vars_["warped_plane"], "XY", "XZ", "YZ").grid(row=0, column=1, sticky="w", padx=4)
    tk.Label(frame3, text="Field-slice index (blank=middle)").grid(row=0, column=2, sticky="e", padx=4, pady=5)
    tk.Entry(frame3, textvariable=vars_["warped_slice"], width=10).grid(row=0, column=3, padx=4)
    tk.Label(frame3, text="Slab thickness um").grid(row=0, column=4, sticky="e", padx=4, pady=5)
    tk.Entry(frame3, textvariable=vars_["warped_slab"], width=10).grid(row=0, column=5, padx=4)
    tk.Label(frame3, text="Grid spacing um").grid(row=1, column=0, sticky="e", padx=4, pady=5)
    tk.Entry(frame3, textvariable=vars_["warped_grid_spacing"], width=10).grid(row=1, column=1, padx=4)
    tk.Label(frame3, text="Warp exaggeration x").grid(row=1, column=2, sticky="e", padx=4, pady=5)
    tk.Entry(frame3, textvariable=vars_["warped_warp_scale"], width=10).grid(row=1, column=3, padx=4)
    tk.Label(frame3, text="Colour metric").grid(row=1, column=4, sticky="e", padx=4, pady=5)
    tk.OptionMenu(frame3, vars_["warped_metric"], "displacement", "jacobian").grid(row=1, column=5, sticky="w", padx=4)
    tk.Label(frame3, text="Context overlay").grid(row=2, column=0, sticky="e", padx=4, pady=5)
    tk.OptionMenu(frame3, vars_["warped_context"], "Baseline mask", "Raw TPM", "None").grid(row=2, column=1, sticky="w", padx=4)

    row += 1
    info = tk.Label(
        root,
        text=(
            "Important: grid step changes field SPACING, not displacement magnitude. "
            "For grid=2, field spacing is 2x the segmentation spacing. "
            "The warped-grid figure is a conceptual material-coordinate visualization; it shows how a reference grid would deform under the estimated field. "
            "Use Safe rendering for normal work."
        ),
        fg="#444444", wraplength=920, justify="left",
    )
    info.grid(row=row, column=0, columnspan=3, sticky="w", padx=8, pady=6)

    def submit():
        try:
            reg = Path(vars_["reg_folder"].get().strip())
            base = Path(vars_["baseline_seg"].get().strip())
            target = Path(vars_["target_seg"].get().strip())
            if not reg.is_dir():
                raise ValueError("Choose a valid registration output folder.")
            if not base.is_file():
                raise ValueError("Choose the baseline segmented volume.")
            if not target.is_file():
                raise ValueError("Choose the target segmented volume.")
            spacing = (float(vars_["spacing_z"].get()), float(vars_["spacing_y"].get()), float(vars_["spacing_x"].get()))
            if min(spacing) <= 0:
                raise ValueError("Voxel spacing must be positive.")
            grid = int(vars_["grid_step"].get())
            if grid < 1:
                raise ValueError("Registration grid step must be >= 1.")
            axis = vars_["axis_order"].get().strip().upper()
            if sorted(axis) != ["X", "Y", "Z"]:
                raise ValueError("Axis order must contain X, Y and Z exactly once, e.g. ZYX.")
            raw_text = vars_["raw_tpm"].get().strip()
            cam_text = vars_["camera_json"].get().strip()
            slice_text = vars_["warped_slice"].get().strip()
            result.update({
                "reg_folder": reg,
                "baseline_seg": base,
                "target_seg": target,
                "raw_tpm": Path(raw_text) if raw_text else None,
                "camera_json": Path(cam_text) if cam_text else None,
                "spacing_zyx": spacing,
                "grid_step": grid,
                "vessel_label": int(vars_["vessel_label"].get()),
                "axis_order": axis,
                "support_radius_um": float(vars_["support_radius"].get()),
                "jac_sigma_um": float(vars_["jac_sigma"].get()),
                "scale_bar_um": float(vars_["scale_bar"].get()),
                "raw_opacity": float(vars_["raw_opacity"].get()),
                "render_profile": vars_["render_profile"].get(),
                "make_video": bool(vars_["make_video"].get()),
                "warped_plane": vars_["warped_plane"].get().strip().upper(),
                "warped_slice_index": int(slice_text) if slice_text else None,
                "warped_slab_um": float(vars_["warped_slab"].get()),
                "warped_grid_spacing_um": float(vars_["warped_grid_spacing"].get()),
                "warped_warp_scale": float(vars_["warped_warp_scale"].get()),
                "warped_metric": vars_["warped_metric"].get().strip().lower(),
                "warped_context": vars_["warped_context"].get().strip(),
            })
            root.destroy()
        except Exception as exc:
            messagebox.showerror("Invalid input", str(exc), parent=root)

    row += 1
    tk.Button(root, text="Build interactive figures", command=submit, width=28).grid(
        row=row, column=0, columnspan=3, pady=12
    )

    root.mainloop()
    if not result:
        raise SystemExit("Canceled by user.")
    return result


def main():
    parser = argparse.ArgumentParser(description="Interactive 3D viewer for distance-mapping registration outputs.")
    parser.add_argument("--folder", default=None, help="Optional registration output folder to pre-fill in the dialog.")
    args = parser.parse_args()

    print(f"INTERACTIVE DISTANCE-MAPPING 3D VIEWER - VERSION {VERSION}")
    settings = open_start_dialog(args.folder)
    configure_render_profile(settings.get("render_profile", "Safe (recommended)"))

    ds = DistanceMappingDataset(
        reg_folder=settings["reg_folder"],
        baseline_path=settings["baseline_seg"],
        target_path=settings["target_seg"],
        raw_path=settings["raw_tpm"],
        spacing_zyx=settings["spacing_zyx"],
        grid_step=settings["grid_step"],
        vessel_label=settings["vessel_label"],
        axis_order=settings["axis_order"],
        support_radius_um=settings["support_radius_um"],
        jac_sigma_um=settings["jac_sigma_um"],
        scale_bar_um=settings["scale_bar_um"],
        raw_opacity=settings["raw_opacity"],
    )

    print("\nDetected registration outputs:\n" + ds.outputs.report())
    ds.validate()
    print("\nGeometry:\n" + ds.info_text())

    camera = load_camera_json(settings["camera_json"])

    out_dir = ds.reg_folder / "interactive_distance_mapping_v5_8"
    out_dir.mkdir(parents=True, exist_ok=True)

    mag = ds.magnitude()
    jac = ds.jacobian()
    jac_smooth = ds.smoothed_jacobian()

    figure_jobs = [
        ("01_Anatomy_3D.html", lambda: make_anatomy_figure(ds, camera), False),
        ("02_Displacement_Magnitude_3D.html", lambda: make_scalar_figure(
            ds, mag, "displacement",
            "Residual non-rigid displacement magnitude",
            "Vessel surface colour is sampled from the native coarse distance-registration field",
            camera,
        ), False),
        ("03_Displacement_Direction_3D.html", lambda: make_direction_figure(ds, camera), False),
        ("04_Jacobian_Raw_3D.html", lambda: make_scalar_figure(
            ds, jac, "jacobian",
            "Raw Jacobian determinant",
            "J < 1 compression | J = 1 no local volume change | J > 1 expansion",
            camera,
        ), False),
        ("05_Jacobian_Smoothed_3D.html", lambda: make_scalar_figure(
            ds, jac_smooth, "jacobian",
            f"Smoothed Jacobian determinant, sigma={ds.jac_sigma_um:g} um",
            "Gaussian smoothing is performed in physical units on the native registration grid",
            camera,
        ), False),
        ("06_Deformation_Demo_3D.html", lambda: make_deformation_demo(ds, camera), False),
        ("07_Displacement_Comparison.html", lambda: make_displacement_comparison(ds, camera), True),
        ("08_Jacobian_Comparison.html", lambda: make_jacobian_comparison(ds, camera), True),
    ]

    print("\nCreating interactive HTML files sequentially:")
    first = None
    for name, builder, sync in figure_jobs:
        print(f"  building {name} ...")
        fig = builder()
        path = out_dir / name
        save_html(fig, path, path.stem, sync_scenes=sync)
        print(f"    saved {path} ({path.stat().st_size / (1024**2):.1f} MB)")
        if first is None:
            first = path
        if settings["make_video"] and name == "06_Deformation_Demo_3D.html":
            video_path = out_dir / "09_Deformation_Demo_360.mp4"
            print(f"\nRendering optional video: {video_path}")
            ok = export_360_mp4(fig, video_path)
            print("  video complete" if ok else "  video skipped/failed; see warning above")
        del fig
        gc.collect()

    # New 2D wrinkling / warped-grid figure
    warped_name = "10_Warped_Grid_2D.html"
    print(f"  building {warped_name} ...")
    warped_fig = make_warped_grid_figure(
        ds,
        plane=settings.get("warped_plane", "XY"),
        center_index=settings.get("warped_slice_index", None),
        slab_um=settings.get("warped_slab_um", 0.0),
        grid_spacing_um=settings.get("warped_grid_spacing_um", 25.0),
        warp_scale=settings.get("warped_warp_scale", 3.0),
        metric=settings.get("warped_metric", "displacement"),
        context=settings.get("warped_context", "Baseline mask"),
    )
    warped_path = out_dir / warped_name
    save_plain_html(warped_fig, warped_path, warped_path.stem)
    print(f"    saved {warped_path} ({warped_path.stat().st_size / (1024**2):.1f} MB)")
    del warped_fig
    gc.collect()

    readme = f"""INTERACTIVE DISTANCE-MAPPING 3D VIEWER V{VERSION}

INPUT
Registration folder: {ds.reg_folder}
Baseline segmentation: {ds.baseline_path}
Target segmentation: {ds.target_path}
Raw TPM: {ds.raw_path or 'none'}
Rendering profile: {settings.get('render_profile', 'Safe (recommended)')}
Mesh step: {MESH_STEP}
Field points max: {MAX_FIELD_POINTS}
Vector points max: {MAX_CONE_POINTS}
Raw TPM points max: {MAX_RAW_POINTS}

GEOMETRY
{ds.info_text()}

DETECTED OUTPUTS
{ds.outputs.report()}

WARPED GRID FIGURE
Plane: {settings.get('warped_plane', 'XY')}
Field-slice index: {settings.get('warped_slice_index', 'middle')}
Slab thickness um: {settings.get('warped_slab_um', 0.0)}
Grid spacing um: {settings.get('warped_grid_spacing_um', 25.0)}
Warp exaggeration x: {settings.get('warped_warp_scale', 3.0)}
Colour metric: {settings.get('warped_metric', 'displacement')}
Context overlay: {settings.get('warped_context', 'Baseline mask')}

IMPORTANT
The vessel mesh stays at full segmentation resolution.
The displacement and Jacobian maps stay at their native registration grid.
Surface colours are interpolated in physical space from the coarse field.
Displacement values remain in micrometres and are not rescaled by grid_step.
The warped-grid figure is a conceptual material-coordinate illustration of how a reference grid would deform under the estimated field.

HTML CONTROLS
Left drag: rotate
Mouse wheel: zoom
Right drag / shift-drag: pan
Legend: show/hide target, raw TPM, or coarse field
Plotly camera icon: export PNG

Keyboard
1 Oblique A
2 Top / XY
3 Front / XZ
4 Side / YZ
5 Oblique B
6 Opposite
7 Low oblique
8 High oblique
C Save camera to browser and download camera_state.json
V Restore saved camera
F Default oblique
R Auto-rotate
S Export PNG

To make all figures start at an exact camera:
1. Open any HTML and position the camera.
2. Press C to download camera_state.json.
3. Re-run this script and select that JSON in the startup dialog.
"""
    (out_dir / "00_VIEWER_README.txt").write_text(readme, encoding="utf-8")

    print("\nDone.")
    print("Open the HTML files in Chrome or Edge.")
    print("Keyboard: 1-8 camera | C save camera | V restore | F reset | R rotate | S PNG")

    if first is not None:
        try:
            webbrowser.open(first.resolve().as_uri())
        except Exception:
            pass


# -----------------------------------------------------------------------------
# V5.5 EXTENSION: 3D WARPED LATTICE / CAGE FIGURE
# -----------------------------------------------------------------------------

VERSION = "5.8-sections-visibility"


def _sample_field_3d_at_xyz_um(field: np.ndarray, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, field_spacing_zyx: Tuple[float, float, float]) -> np.ndarray:
    fz, fy, fx = field_spacing_zyx
    coords = np.vstack([
        Z.ravel() / float(fz),
        Y.ravel() / float(fy),
        X.ravel() / float(fx),
    ])
    vals = ndi.map_coordinates(np.asarray(field, dtype=np.float32), coords, order=1, mode="nearest")
    return vals.reshape(X.shape).astype(np.float32)


def _line_color_for_value(value: float, colorscale, cmin: float, cmax: float):
    return _colors_from_values(np.array([value], dtype=np.float32), colorscale, cmin, cmax)[0]


def _add_segment_colored_lattice(fig: go.Figure, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, S: np.ndarray, colorscale, cmin: float, cmax: float, line_width: float = 4.0):
    first = True
    nz, ny, nx = X.shape

    # X-direction segments
    for kz in range(nz):
        for jy in range(ny):
            for ix in range(nx - 1):
                val = float(0.5 * (S[kz, jy, ix] + S[kz, jy, ix + 1]))
                fig.add_trace(go.Scatter3d(
                    x=[float(X[kz, jy, ix]), float(X[kz, jy, ix + 1])],
                    y=[float(Y[kz, jy, ix]), float(Y[kz, jy, ix + 1])],
                    z=[float(Z[kz, jy, ix]), float(Z[kz, jy, ix + 1])],
                    mode="lines",
                    line=dict(color=_line_color_for_value(val, colorscale, cmin, cmax), width=line_width),
                    name="Warped lattice",
                    legendgroup="warped_lattice",
                    showlegend=first,
                    hovertemplate=f"Warped lattice<br>Value: {val:.4f}<extra></extra>",
                ))
                first = False

    # Y-direction segments
    for kz in range(nz):
        for jy in range(ny - 1):
            for ix in range(nx):
                val = float(0.5 * (S[kz, jy, ix] + S[kz, jy + 1, ix]))
                fig.add_trace(go.Scatter3d(
                    x=[float(X[kz, jy, ix]), float(X[kz, jy + 1, ix])],
                    y=[float(Y[kz, jy, ix]), float(Y[kz, jy + 1, ix])],
                    z=[float(Z[kz, jy, ix]), float(Z[kz, jy + 1, ix])],
                    mode="lines",
                    line=dict(color=_line_color_for_value(val, colorscale, cmin, cmax), width=line_width),
                    name="Warped lattice",
                    legendgroup="warped_lattice",
                    showlegend=False,
                    hovertemplate=f"Warped lattice<br>Value: {val:.4f}<extra></extra>",
                ))

    # Z-direction segments
    for kz in range(nz - 1):
        for jy in range(ny):
            for ix in range(nx):
                val = float(0.5 * (S[kz, jy, ix] + S[kz + 1, jy, ix]))
                fig.add_trace(go.Scatter3d(
                    x=[float(X[kz, jy, ix]), float(X[kz + 1, jy, ix])],
                    y=[float(Y[kz, jy, ix]), float(Y[kz + 1, jy, ix])],
                    z=[float(Z[kz, jy, ix]), float(Z[kz + 1, jy, ix])],
                    mode="lines",
                    line=dict(color=_line_color_for_value(val, colorscale, cmin, cmax), width=line_width),
                    name="Warped lattice",
                    legendgroup="warped_lattice",
                    showlegend=False,
                    hovertemplate=f"Warped lattice<br>Value: {val:.4f}<extra></extra>",
                ))


def make_warped_lattice_3d_figure(
    ds: DistanceMappingDataset,
    grid_spacing_um: float = 60.0,
    warp_scale: float = 3.0,
    metric: str = "displacement",
    context: str = "Baseline vessels",
    camera=None,
):
    xmax, ymax, zmax = ds.physical_extent_xyz()
    x_nodes = _grid_axis(xmax, grid_spacing_um)
    y_nodes = _grid_axis(ymax, grid_spacing_um)
    z_nodes = _grid_axis(zmax, grid_spacing_um)

    Z0, Y0, X0 = np.meshgrid(z_nodes, y_nodes, x_nodes, indexing='ij')

    dx, dy, dz = ds.components()
    Ux = _sample_field_3d_at_xyz_um(dx, X0, Y0, Z0, ds.field_spacing_zyx)
    Uy = _sample_field_3d_at_xyz_um(dy, X0, Y0, Z0, ds.field_spacing_zyx)
    Uz = _sample_field_3d_at_xyz_um(dz, X0, Y0, Z0, ds.field_spacing_zyx)

    if str(metric).lower().startswith('jac'):
        scalar = ds.smoothed_jacobian()
        scalar_title = f"Smoothed Jacobian (sigma={ds.jac_sigma_um:g} um)"
        metric_kind = 'jacobian'
        colorscale = 'RdBu_r'
    else:
        scalar = ds.magnitude()
        scalar_title = 'Residual displacement magnitude'
        metric_kind = 'displacement'
        colorscale = 'Viridis'

    S = _sample_field_3d_at_xyz_um(scalar, X0, Y0, Z0, ds.field_spacing_zyx)
    Xw = X0 + float(warp_scale) * Ux
    Yw = Y0 + float(warp_scale) * Uy
    Zw = Z0 + float(warp_scale) * Uz

    if metric_kind == 'jacobian':
        cmin, cmax = metric_limits(scalar, 'jacobian')
        colorbar_title = 'Jacobian J'
    else:
        cmin, cmax = metric_limits(scalar, 'displacement')
        colorbar_title = 'Displacement (um)'

    fig = go.Figure()

    context_norm = str(context).strip().lower()
    if context_norm.startswith('baseline'):
        base = baseline_mesh_trace(ds, opacity=0.18, visible=True, name='Baseline vessels')
        base.color = 'rgb(185,185,185)'
        fig.add_trace(base)
    if context_norm.startswith('target'):
        fig.add_trace(target_mesh_trace(ds, opacity=0.18, visible=True))

    # reference undeformed lattice
    # Build continuous polylines for the reference lattice so it stays light.
    xref = []
    yref = []
    zref = []
    nz, ny, nx = X0.shape
    for kz in range(nz):
        for jy in range(ny):
            xref.extend(X0[kz, jy, :].tolist() + [None])
            yref.extend(Y0[kz, jy, :].tolist() + [None])
            zref.extend(Z0[kz, jy, :].tolist() + [None])
    for kz in range(nz):
        for ix in range(nx):
            xref.extend(X0[kz, :, ix].tolist() + [None])
            yref.extend(Y0[kz, :, ix].tolist() + [None])
            zref.extend(Z0[kz, :, ix].tolist() + [None])
    for jy in range(ny):
        for ix in range(nx):
            xref.extend(X0[:, jy, ix].tolist() + [None])
            yref.extend(Y0[:, jy, ix].tolist() + [None])
            zref.extend(Z0[:, jy, ix].tolist() + [None])
    fig.add_trace(go.Scatter3d(
        x=xref, y=yref, z=zref,
        mode='lines',
        line=dict(color='rgba(90,90,90,0.28)', width=2),
        name='Reference lattice',
        hoverinfo='skip',
    ))

    _add_segment_colored_lattice(fig, Xw, Yw, Zw, S, colorscale, cmin, cmax, line_width=4.0)

    # Invisible marker trace only to show the colorbar.
    cb_kwargs = dict(
        x=[float(Xw.flat[0])], y=[float(Yw.flat[0])], z=[float(Zw.flat[0])],
        mode='markers',
        marker=dict(size=0.1, opacity=0.0, color=[float(S.flat[0])], colorscale=colorscale, cmin=cmin, cmax=cmax,
                    colorbar=dict(title=colorbar_title, thickness=18, len=0.68)),
        name=scalar_title,
        showlegend=False,
        hoverinfo='skip',
    )
    if metric_kind == 'jacobian':
        cb_kwargs['marker']['cmid'] = 1.0
    fig.add_trace(go.Scatter3d(**cb_kwargs))

    fig.add_trace(bounding_box_trace(ds))
    fig.add_trace(scale_bar_trace(ds))

    fig.update_layout(
        title=dict(
            text=(
                f"Warped 3D reference lattice coloured by {scalar_title.lower()}"
                f"<br><sup>Conceptual material-coordinate lattice | grid spacing {grid_spacing_um:g} um | warp exaggeration x{warp_scale:g} | colours show {'smoothed Jacobian' if metric_kind == 'jacobian' else 'residual displacement magnitude'}</sup>"
            ), x=0.5, xanchor='center'
        ),
        scene=scene_layout(ds, camera),
        width=FIGURE_WIDTH, height=FIGURE_HEIGHT,
        margin=dict(l=0, r=25, b=0, t=140),
        legend=dict(x=0.01, y=0.01, xanchor='left', yanchor='bottom'),
        updatemenus=[camera_menu('scene')],
    )
    return fig


def open_start_dialog(cli_folder: Optional[str] = None):
    """Extended startup form with warped-grid and warped-lattice settings."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except Exception as exc:
        raise SystemExit(f"Tkinter is required for the startup dialog: {exc}")

    root = tk.Tk()
    root.title("Distance-Mapping Viewer V5.8")
    root.attributes("-topmost", True)
    root.resizable(True, False)

    vars_ = {
        "reg_folder": tk.StringVar(value=cli_folder or ""),
        "baseline_seg": tk.StringVar(),
        "target_seg": tk.StringVar(),
        "raw_tpm": tk.StringVar(),
        "spacing_z": tk.StringVar(value="1.0"),
        "spacing_y": tk.StringVar(value="1.0"),
        "spacing_x": tk.StringVar(value="1.0"),
        "grid_step": tk.StringVar(value="2"),
        "vessel_label": tk.StringVar(value="1"),
        "axis_order": tk.StringVar(value="ZYX"),
        "support_radius": tk.StringVar(value=str(DEFAULT_FIELD_SUPPORT_RADIUS_UM)),
        "jac_sigma": tk.StringVar(value=str(DEFAULT_JACOBIAN_SIGMA_UM)),
        "scale_bar": tk.StringVar(value=str(DEFAULT_SCALE_BAR_UM)),
        "raw_opacity": tk.StringVar(value=str(RAW_POINT_OPACITY)),
        "render_profile": tk.StringVar(value="Safe (recommended)"),
        "make_video": tk.BooleanVar(value=False),
        "camera_json": tk.StringVar(),
        "warped_plane": tk.StringVar(value="XY"),
        "warped_slice": tk.StringVar(value=""),
        "warped_slab": tk.StringVar(value="0"),
        "warped_grid_spacing": tk.StringVar(value="25"),
        "warped_warp_scale": tk.StringVar(value="3"),
        "warped_metric": tk.StringVar(value="displacement"),
        "warped_context": tk.StringVar(value="Baseline mask"),
        "lattice_grid_spacing": tk.StringVar(value="60"),
        "lattice_warp_scale": tk.StringVar(value="3"),
        "lattice_metric": tk.StringVar(value="displacement"),
        "lattice_context": tk.StringVar(value="Baseline vessels"),
    }

    result = {}

    def choose_folder(var):
        p = filedialog.askdirectory(parent=root)
        if p:
            var.set(p)

    def choose_volume(var, infer_spacing=False):
        p = filedialog.askopenfilename(
            parent=root,
            filetypes=[('3D volumes', '*.tif *.tiff *.nii *.nii.gz *.npy *.npz'), ('All files', '*.*')],
        )
        if p:
            var.set(p)
            if infer_spacing:
                inferred = _infer_isotropic_spacing_from_filename(Path(p))
                if inferred is not None:
                    vars_['spacing_z'].set(str(inferred))
                    vars_['spacing_y'].set(str(inferred))
                    vars_['spacing_x'].set(str(inferred))
                vars_['axis_order'].set(_read_tiff_axes_hint(Path(p)))

    def choose_camera():
        p = filedialog.askopenfilename(parent=root, filetypes=[('JSON', '*.json'), ('All files', '*.*')])
        if p:
            vars_['camera_json'].set(p)

    row = 0
    tk.Label(root, text='Registration output folder').grid(row=row, column=0, sticky='w', padx=8, pady=5)
    tk.Entry(root, textvariable=vars_['reg_folder'], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text='Browse', command=lambda: choose_folder(vars_['reg_folder'])).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text='Baseline segmented volume').grid(row=row, column=0, sticky='w', padx=8, pady=5)
    tk.Entry(root, textvariable=vars_['baseline_seg'], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text='Browse', command=lambda: choose_volume(vars_['baseline_seg'], True)).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text='Target segmented volume').grid(row=row, column=0, sticky='w', padx=8, pady=5)
    tk.Entry(root, textvariable=vars_['target_seg'], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text='Browse', command=lambda: choose_volume(vars_['target_seg'], False)).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text='Raw baseline TPM, optional').grid(row=row, column=0, sticky='w', padx=8, pady=5)
    tk.Entry(root, textvariable=vars_['raw_tpm'], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text='Browse', command=lambda: choose_volume(vars_['raw_tpm'], False)).grid(row=row, column=2, padx=8)

    row += 1
    tk.Label(root, text='Optional camera JSON').grid(row=row, column=0, sticky='w', padx=8, pady=5)
    tk.Entry(root, textvariable=vars_['camera_json'], width=72).grid(row=row, column=1, padx=5)
    tk.Button(root, text='Browse', command=choose_camera).grid(row=row, column=2, padx=8)

    row += 1
    frame = tk.LabelFrame(root, text='Physical geometry')
    frame.grid(row=row, column=0, columnspan=3, sticky='ew', padx=8, pady=8)
    labels = [
        ('Z um/voxel', 'spacing_z'), ('Y um/voxel', 'spacing_y'), ('X um/voxel', 'spacing_x'),
        ('Registration grid step', 'grid_step'), ('Vessel label', 'vessel_label'), ('Axis order', 'axis_order'),
    ]
    for i, (lab, key) in enumerate(labels):
        tk.Label(frame, text=lab).grid(row=0, column=i * 2, sticky='e', padx=4, pady=5)
        tk.Entry(frame, textvariable=vars_[key], width=9).grid(row=0, column=i * 2 + 1, padx=4, pady=5)

    row += 1
    frame2 = tk.LabelFrame(root, text='3D visualization')
    frame2.grid(row=row, column=0, columnspan=3, sticky='ew', padx=8, pady=8)
    labels2 = [
        ('Field support radius um', 'support_radius'), ('Jacobian smooth sigma um', 'jac_sigma'),
        ('Scale bar um', 'scale_bar'), ('Raw TPM opacity', 'raw_opacity'),
    ]
    for i, (lab, key) in enumerate(labels2):
        tk.Label(frame2, text=lab).grid(row=0, column=i * 2, sticky='e', padx=4, pady=5)
        tk.Entry(frame2, textvariable=vars_[key], width=10).grid(row=0, column=i * 2 + 1, padx=4, pady=5)
    tk.Checkbutton(frame2, text='Also render 360 degree MP4', variable=vars_['make_video']).grid(row=1, column=0, columnspan=4, sticky='w', padx=4, pady=4)
    tk.Label(frame2, text='Rendering quality').grid(row=1, column=4, sticky='e', padx=4, pady=4)
    tk.OptionMenu(frame2, vars_['render_profile'], *RENDER_PROFILES.keys()).grid(row=1, column=5, columnspan=2, sticky='w', padx=4, pady=4)

    row += 1
    frame3 = tk.LabelFrame(root, text='2D sections + warped-grid figure')
    frame3.grid(row=row, column=0, columnspan=3, sticky='ew', padx=8, pady=8)
    tk.Label(frame3, text='Plane').grid(row=0, column=0, sticky='e', padx=4, pady=5)
    tk.OptionMenu(frame3, vars_['warped_plane'], 'XY', 'XZ', 'YZ').grid(row=0, column=1, sticky='w', padx=4)
    tk.Label(frame3, text='Field-slice index (blank=middle)').grid(row=0, column=2, sticky='e', padx=4, pady=5)
    tk.Entry(frame3, textvariable=vars_['warped_slice'], width=10).grid(row=0, column=3, padx=4)
    tk.Label(frame3, text='Slab thickness um').grid(row=0, column=4, sticky='e', padx=4, pady=5)
    tk.Entry(frame3, textvariable=vars_['warped_slab'], width=10).grid(row=0, column=5, padx=4)
    tk.Label(frame3, text='Grid spacing um').grid(row=1, column=0, sticky='e', padx=4, pady=5)
    tk.Entry(frame3, textvariable=vars_['warped_grid_spacing'], width=10).grid(row=1, column=1, padx=4)
    tk.Label(frame3, text='Warp exaggeration x').grid(row=1, column=2, sticky='e', padx=4, pady=5)
    tk.Entry(frame3, textvariable=vars_['warped_warp_scale'], width=10).grid(row=1, column=3, padx=4)
    tk.Label(frame3, text='Colour metric').grid(row=1, column=4, sticky='e', padx=4, pady=5)
    tk.OptionMenu(frame3, vars_['warped_metric'], 'displacement', 'jacobian').grid(row=1, column=5, sticky='w', padx=4)
    tk.Label(frame3, text='Context overlay').grid(row=2, column=0, sticky='e', padx=4, pady=5)
    tk.OptionMenu(frame3, vars_['warped_context'], 'Baseline mask', 'Raw TPM', 'None').grid(row=2, column=1, sticky='w', padx=4)

    row += 1
    frame4 = tk.LabelFrame(root, text='3D warped-lattice figure')
    frame4.grid(row=row, column=0, columnspan=3, sticky='ew', padx=8, pady=8)
    tk.Label(frame4, text='Grid spacing um').grid(row=0, column=0, sticky='e', padx=4, pady=5)
    tk.Entry(frame4, textvariable=vars_['lattice_grid_spacing'], width=10).grid(row=0, column=1, padx=4)
    tk.Label(frame4, text='Warp exaggeration x').grid(row=0, column=2, sticky='e', padx=4, pady=5)
    tk.Entry(frame4, textvariable=vars_['lattice_warp_scale'], width=10).grid(row=0, column=3, padx=4)
    tk.Label(frame4, text='Colour metric').grid(row=0, column=4, sticky='e', padx=4, pady=5)
    tk.OptionMenu(frame4, vars_['lattice_metric'], 'displacement', 'jacobian').grid(row=0, column=5, sticky='w', padx=4)
    tk.Label(frame4, text='Context overlay').grid(row=1, column=0, sticky='e', padx=4, pady=5)
    tk.OptionMenu(frame4, vars_['lattice_context'], 'Baseline vessels', 'Target vessels', 'None').grid(row=1, column=1, sticky='w', padx=4)

    row += 1
    info = tk.Label(root, text=(
        'Important: grid step changes field SPACING, not displacement magnitude. '
        'For grid=2, field spacing is 2x the segmentation spacing. '
        'The warped-grid and warped-lattice figures are conceptual material-coordinate visualizations showing how a reference grid/cage would deform under the estimated field. '
        'Use Safe rendering for normal work.'
    ), fg='#444444', wraplength=940, justify='left')
    info.grid(row=row, column=0, columnspan=3, sticky='w', padx=8, pady=6)

    def submit():
        try:
            reg = Path(vars_['reg_folder'].get().strip())
            base = Path(vars_['baseline_seg'].get().strip())
            target = Path(vars_['target_seg'].get().strip())
            if not reg.is_dir():
                raise ValueError('Choose a valid registration output folder.')
            if not base.is_file():
                raise ValueError('Choose the baseline segmented volume.')
            if not target.is_file():
                raise ValueError('Choose the target segmented volume.')
            spacing = (float(vars_['spacing_z'].get()), float(vars_['spacing_y'].get()), float(vars_['spacing_x'].get()))
            if min(spacing) <= 0:
                raise ValueError('Voxel spacing must be positive.')
            grid = int(vars_['grid_step'].get())
            if grid < 1:
                raise ValueError('Registration grid step must be >= 1.')
            axis = vars_['axis_order'].get().strip().upper()
            if sorted(axis) != ['X', 'Y', 'Z']:
                raise ValueError('Axis order must contain X, Y and Z exactly once, e.g. ZYX.')
            raw_text = vars_['raw_tpm'].get().strip()
            cam_text = vars_['camera_json'].get().strip()
            slice_text = vars_['warped_slice'].get().strip()
            result.update({
                'reg_folder': reg,
                'baseline_seg': base,
                'target_seg': target,
                'raw_tpm': Path(raw_text) if raw_text else None,
                'camera_json': Path(cam_text) if cam_text else None,
                'spacing_zyx': spacing,
                'grid_step': grid,
                'vessel_label': int(vars_['vessel_label'].get()),
                'axis_order': axis,
                'support_radius_um': float(vars_['support_radius'].get()),
                'jac_sigma_um': float(vars_['jac_sigma'].get()),
                'scale_bar_um': float(vars_['scale_bar'].get()),
                'raw_opacity': float(vars_['raw_opacity'].get()),
                'render_profile': vars_['render_profile'].get(),
                'make_video': bool(vars_['make_video'].get()),
                'warped_plane': vars_['warped_plane'].get().strip().upper(),
                'warped_slice_index': int(slice_text) if slice_text else None,
                'warped_slab_um': float(vars_['warped_slab'].get()),
                'warped_grid_spacing_um': float(vars_['warped_grid_spacing'].get()),
                'warped_warp_scale': float(vars_['warped_warp_scale'].get()),
                'warped_metric': vars_['warped_metric'].get().strip().lower(),
                'warped_context': vars_['warped_context'].get().strip(),
                'lattice_grid_spacing_um': float(vars_['lattice_grid_spacing'].get()),
                'lattice_warp_scale': float(vars_['lattice_warp_scale'].get()),
                'lattice_metric': vars_['lattice_metric'].get().strip().lower(),
                'lattice_context': vars_['lattice_context'].get().strip(),
            })
            root.destroy()
        except Exception as exc:
            messagebox.showerror('Invalid input', str(exc), parent=root)

    row += 1
    tk.Button(root, text='Build interactive figures', command=submit, width=28).grid(row=row, column=0, columnspan=3, pady=12)

    root.mainloop()
    if not result:
        raise SystemExit('Canceled by user.')
    return result



# -----------------------------------------------------------------------------
# V5.8 ORTHOGONAL 2D SECTION VIEWER
# -----------------------------------------------------------------------------


def _section_metric(ds: DistanceMappingDataset, metric: str):
    if str(metric).lower().startswith("jac"):
        field = ds.smoothed_jacobian()
        kind = "jacobian"
        title = f"Smoothed Jacobian (sigma={ds.jac_sigma_um:g} um)"
        colorscale = "RdBu_r"
        cmin, cmax = metric_limits(field, "jacobian")
        colorbar_title = "Jacobian J"
    else:
        field = ds.magnitude()
        kind = "displacement"
        title = "Residual displacement magnitude"
        colorscale = "Viridis"
        cmin, cmax = metric_limits(field, "displacement")
        colorbar_title = "Displacement (um)"
    return field.astype(np.float32, copy=False), kind, title, colorscale, float(cmin), float(cmax), colorbar_title


def make_orthogonal_sections_figure(ds: DistanceMappingDataset, metric: str = "displacement"):
    field, kind, title, colorscale, cmin, cmax, colorbar_title = _section_metric(ds, metric)
    mask = coarse_vessel_mask(ds)
    nz, ny, nx = field.shape
    fz, fy, fx = ds.field_spacing_zyx
    iz, iy, ix = nz // 2, ny // 2, nx // 2

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            f"XY | Z = {iz} ({iz*fz:.1f} um)",
            f"XZ | Y = {iy} ({iy*fy:.1f} um)",
            f"YZ | X = {ix} ({ix*fx:.1f} um)",
        ),
        horizontal_spacing=0.065,
    )

    x = np.arange(nx, dtype=np.float32) * fx
    y = np.arange(ny, dtype=np.float32) * fy
    z = np.arange(nz, dtype=np.float32) * fz

    heatmap_kw = dict(colorscale=colorscale, zmin=cmin, zmax=cmax, hoverongaps=False)
    if kind == "jacobian":
        heatmap_kw["zmid"] = 1.0

    fig.add_trace(go.Heatmap(
        z=field[iz, :, :], x=x, y=y,
        colorbar=dict(title=colorbar_title, thickness=16, len=0.72, x=0.31),
        showscale=True, name=f"{title} XY",
        hovertemplate="X: %{x:.1f} um<br>Y: %{y:.1f} um<br>Value: %{z:.4f}<extra></extra>",
        **heatmap_kw,
    ), row=1, col=1)
    fig.add_trace(go.Contour(
        z=mask[iz, :, :].astype(np.uint8), x=x, y=y,
        contours=dict(start=0.5, end=0.5, size=1, coloring="lines"),
        line=dict(color="rgba(20,20,20,0.78)", width=1.0),
        showscale=False, hoverinfo="skip", name="Vessel contours", showlegend=True,
    ), row=1, col=1)

    fig.add_trace(go.Heatmap(
        z=field[:, iy, :], x=x, y=z,
        showscale=False, name=f"{title} XZ",
        hovertemplate="X: %{x:.1f} um<br>Z: %{y:.1f} um<br>Value: %{z:.4f}<extra></extra>",
        **heatmap_kw,
    ), row=1, col=2)
    fig.add_trace(go.Contour(
        z=mask[:, iy, :].astype(np.uint8), x=x, y=z,
        contours=dict(start=0.5, end=0.5, size=1, coloring="lines"),
        line=dict(color="rgba(20,20,20,0.78)", width=1.0),
        showscale=False, hoverinfo="skip", name="Vessel contours", showlegend=False,
    ), row=1, col=2)

    fig.add_trace(go.Heatmap(
        z=field[:, :, ix], x=y, y=z,
        showscale=False, name=f"{title} YZ",
        hovertemplate="Y: %{x:.1f} um<br>Z: %{y:.1f} um<br>Value: %{z:.4f}<extra></extra>",
        **heatmap_kw,
    ), row=1, col=3)
    fig.add_trace(go.Contour(
        z=mask[:, :, ix].astype(np.uint8), x=y, y=z,
        contours=dict(start=0.5, end=0.5, size=1, coloring="lines"),
        line=dict(color="rgba(20,20,20,0.78)", width=1.0),
        showscale=False, hoverinfo="skip", name="Vessel contours", showlegend=False,
    ), row=1, col=3)

    for col in (1, 2, 3):
        fig.update_xaxes(showgrid=False, zeroline=False, constrain="domain", row=1, col=col)
    fig.update_yaxes(showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_yaxes(showgrid=False, zeroline=False, scaleanchor="x2", scaleratio=1, row=1, col=2)
    fig.update_yaxes(showgrid=False, zeroline=False, scaleanchor="x3", scaleratio=1, row=1, col=3)

    fig.update_xaxes(title_text="X (um)", row=1, col=1)
    fig.update_yaxes(title_text="Y (um)", row=1, col=1)
    fig.update_xaxes(title_text="X (um)", row=1, col=2)
    fig.update_yaxes(title_text="Z (um)", row=1, col=2)
    fig.update_xaxes(title_text="Y (um)", row=1, col=3)
    fig.update_yaxes(title_text="Z (um)", row=1, col=3)

    fig.update_layout(
        title=dict(
            text=f"Orthogonal 2D sections | {title}<br><sup>Use the slice controls to move independently through XY, XZ and YZ</sup>",
            x=0.5, xanchor="center",
        ),
        width=1560, height=650,
        margin=dict(l=55, r=25, b=70, t=115),
        template="plotly_white",
        legend=dict(x=0.01, y=-0.14, orientation="h"),
    )
    return fig


def _b64_array(arr: np.ndarray, dtype) -> str:
    data = np.ascontiguousarray(arr, dtype=dtype)
    return base64.b64encode(data.tobytes(order="C")).decode("ascii")


def save_orthogonal_sections_html(fig: go.Figure, path: Path, ds: DistanceMappingDataset, metric: str):
    field, _, _, _, _, _, _ = _section_metric(ds, metric)
    mask = coarse_vessel_mask(ds).astype(np.uint8, copy=False)
    nz, ny, nx = field.shape
    fz, fy, fx = ds.field_spacing_zyx
    field_b64 = _b64_array(field.astype("<f4", copy=False), np.dtype("<f4"))
    mask_b64 = _b64_array(mask, np.uint8)

    html = pio.to_html(fig, include_plotlyjs=True, full_html=True, config=common_config(path.stem))

    script = r'''
<style>
#dm-sections {position:fixed;right:12px;top:12px;z-index:10000;width:300px;background:rgba(255,255,255,.97);border:1px solid #bbb;border-radius:8px;padding:10px;font:12px/1.35 Arial,sans-serif;box-shadow:0 3px 14px rgba(0,0,0,.14)}
#dm-sections .title{font-weight:700;font-size:13px;margin-bottom:8px}#dm-sections .row{margin:9px 0;padding-top:7px;border-top:1px solid #ddd}#dm-sections label{display:block;font-weight:700;margin-bottom:4px}#dm-sections input[type=range]{width:100%}#dm-sections input[type=number]{width:74px}#dm-sections .controls{display:flex;gap:7px;align-items:center}#dm-sections .value{color:#555;margin-left:auto}#dm-sections .note{font-size:11px;color:#666;margin-top:8px}
</style>
<script>
(function(){
  const gd=document.querySelector('.plotly-graph-div'); if(!gd)return;
  const shape=__SHAPE__, spacing=__SPACING__;
  function decodeBytes(b64){const bin=atob(b64),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return u;}
  const fb=decodeBytes('__FIELD_B64__'); const field=new Float32Array(fb.buffer,fb.byteOffset,Math.floor(fb.byteLength/4));
  const mb=decodeBytes('__MASK_B64__'); const mask=new Uint8Array(mb.buffer,mb.byteOffset,mb.byteLength);
  const nz=shape[0],ny=shape[1],nx=shape[2],fz=spacing[0],fy=spacing[1],fx=spacing[2];
  const idx=(z,y,x)=>(z*ny+y)*nx+x;
  function xy(z,a){const out=new Array(ny);for(let y=0;y<ny;y++){const r=new Array(nx);for(let x=0;x<nx;x++)r[x]=a[idx(z,y,x)];out[y]=r;}return out;}
  function xz(y,a){const out=new Array(nz);for(let z=0;z<nz;z++){const r=new Array(nx);for(let x=0;x<nx;x++)r[x]=a[idx(z,y,x)];out[z]=r;}return out;}
  function yz(x,a){const out=new Array(nz);for(let z=0;z<nz;z++){const r=new Array(ny);for(let y=0;y<ny;y++)r[y]=a[idx(z,y,x)];out[z]=r;}return out;}
  function clamp(v,max){v=Math.round(Number(v));if(!Number.isFinite(v))v=0;return Math.max(0,Math.min(max,v));}
  function sync(id,v,um){const r=document.getElementById(id+'-range'),n=document.getElementById(id+'-num'),t=document.getElementById(id+'-value');if(r)r.value=v;if(n)n.value=v;if(t)t.textContent=um+' um';}
  function setXY(v){v=clamp(v,nz-1);Plotly.restyle(gd,{z:[xy(v,field)]},[0]);Plotly.restyle(gd,{z:[xy(v,mask)]},[1]);Plotly.relayout(gd,{'annotations[0].text':`XY | Z = ${v} (${(v*fz).toFixed(1)} um)`});sync('xy',v,(v*fz).toFixed(1));}
  function setXZ(v){v=clamp(v,ny-1);Plotly.restyle(gd,{z:[xz(v,field)]},[2]);Plotly.restyle(gd,{z:[xz(v,mask)]},[3]);Plotly.relayout(gd,{'annotations[1].text':`XZ | Y = ${v} (${(v*fy).toFixed(1)} um)`});sync('xz',v,(v*fy).toFixed(1));}
  function setYZ(v){v=clamp(v,nx-1);Plotly.restyle(gd,{z:[yz(v,field)]},[4]);Plotly.restyle(gd,{z:[yz(v,mask)]},[5]);Plotly.relayout(gd,{'annotations[2].text':`YZ | X = ${v} (${(v*fx).toFixed(1)} um)`});sync('yz',v,(v*fx).toFixed(1));}
  function addRow(parent,id,label,max,start,setter){const d=document.createElement('div');d.className='row';const l=document.createElement('label');l.textContent=label;d.appendChild(l);const c=document.createElement('div');c.className='controls';const r=document.createElement('input');r.type='range';r.id=id+'-range';r.min=0;r.max=max;r.step=1;r.value=start;const n=document.createElement('input');n.type='number';n.id=id+'-num';n.min=0;n.max=max;n.step=1;n.value=start;const val=document.createElement('span');val.id=id+'-value';val.className='value';c.appendChild(r);c.appendChild(n);c.appendChild(val);d.appendChild(c);r.addEventListener('input',()=>setter(r.value));n.addEventListener('change',()=>setter(n.value));parent.appendChild(d);setter(start);}
  const p=document.createElement('div');p.id='dm-sections';const t=document.createElement('div');t.className='title';t.textContent='2D section controls';p.appendChild(t);
  addRow(p,'xy','XY: choose Z slice',nz-1,Math.floor(nz/2),setXY);
  addRow(p,'xz','XZ: choose Y slice',ny-1,Math.floor(ny/2),setXZ);
  addRow(p,'yz','YZ: choose X slice',nx-1,Math.floor(nx/2),setYZ);
  const rr=document.createElement('div');rr.className='row';const cb=document.createElement('input');cb.type='checkbox';cb.checked=true;const lab=document.createElement('span');lab.textContent=' Show vessel contours';rr.appendChild(cb);rr.appendChild(lab);cb.addEventListener('change',()=>Plotly.restyle(gd,{visible:cb.checked},[1,3,5]));p.appendChild(rr);
  const note=document.createElement('div');note.className='note';note.textContent='Slice number = native registration-field index. Physical position is shown next to it.';p.appendChild(note);document.body.appendChild(p);
})();
</script>
'''
    script = script.replace("__SHAPE__", json.dumps([nz, ny, nx]))
    script = script.replace("__SPACING__", json.dumps([float(fz), float(fy), float(fx)]))
    script = script.replace("__FIELD_B64__", field_b64)
    script = script.replace("__MASK_B64__", mask_b64)
    html = html.replace("</body>", script + "</body>")
    path.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description='Interactive 3D viewer for distance-mapping registration outputs.')
    parser.add_argument('--folder', default=None, help='Optional registration output folder to pre-fill in the dialog.')
    args = parser.parse_args()

    print(f'INTERACTIVE DISTANCE-MAPPING 3D VIEWER - VERSION {VERSION}')
    settings = open_start_dialog(args.folder)
    configure_render_profile(settings.get('render_profile', 'Safe (recommended)'))

    ds = DistanceMappingDataset(
        reg_folder=settings['reg_folder'],
        baseline_path=settings['baseline_seg'],
        target_path=settings['target_seg'],
        raw_path=settings['raw_tpm'],
        spacing_zyx=settings['spacing_zyx'],
        grid_step=settings['grid_step'],
        vessel_label=settings['vessel_label'],
        axis_order=settings['axis_order'],
        support_radius_um=settings['support_radius_um'],
        jac_sigma_um=settings['jac_sigma_um'],
        scale_bar_um=settings['scale_bar_um'],
        raw_opacity=settings['raw_opacity'],
    )

    print('\nDetected registration outputs:\n' + ds.outputs.report())
    ds.validate()
    print('\nGeometry:\n' + ds.info_text())

    camera = load_camera_json(settings['camera_json'])
    out_dir = ds.reg_folder / 'interactive_distance_mapping_v5_8'
    out_dir.mkdir(parents=True, exist_ok=True)

    mag = ds.magnitude()
    jac = ds.jacobian()
    jac_smooth = ds.smoothed_jacobian()

    figure_jobs = [
        ('01_Anatomy_3D.html', lambda: make_anatomy_figure(ds, camera), False),
        ('02_Displacement_Magnitude_3D.html', lambda: make_scalar_figure(ds, mag, 'displacement', 'Residual non-rigid displacement magnitude', 'Vessel surface colour is sampled from the native coarse distance-registration field', camera), False),
        ('03_Displacement_Direction_3D.html', lambda: make_direction_figure(ds, camera), False),
        ('04_Jacobian_Raw_3D.html', lambda: make_scalar_figure(ds, jac, 'jacobian', 'Raw Jacobian determinant', 'J < 1 compression | J = 1 no local volume change | J > 1 expansion', camera), False),
        ('05_Jacobian_Smoothed_3D.html', lambda: make_scalar_figure(ds, jac_smooth, 'jacobian', f'Smoothed Jacobian determinant, sigma={ds.jac_sigma_um:g} um', 'Gaussian smoothing is performed in physical units on the native registration grid', camera), False),
        ('06_Deformation_Demo_3D.html', lambda: make_deformation_demo(ds, camera), False),
        ('07_Displacement_Comparison.html', lambda: make_displacement_comparison(ds, camera), True),
        ('08_Jacobian_Comparison.html', lambda: make_jacobian_comparison(ds, camera), True),
    ]

    print('\nCreating interactive HTML files sequentially:')
    first = None
    for name, builder, sync in figure_jobs:
        print(f'  building {name} ...')
        fig = builder()
        path = out_dir / name
        save_html(fig, path, path.stem, sync_scenes=sync)
        print(f'    saved {path} ({path.stat().st_size / (1024**2):.1f} MB)')
        if first is None:
            first = path
        if settings['make_video'] and name == '06_Deformation_Demo_3D.html':
            video_path = out_dir / '09_Deformation_Demo_360.mp4'
            print(f'\nRendering optional video: {video_path}')
            ok = export_360_mp4(fig, video_path)
            print('  video complete' if ok else '  video skipped/failed; see warning above')
        del fig
        gc.collect()

    sections_name = '10_Orthogonal_Sections_2D.html'
    print(f'  building {sections_name} ...')
    sections_fig = make_orthogonal_sections_figure(
        ds,
        metric=settings.get('warped_metric', 'displacement'),
    )
    sections_path = out_dir / sections_name
    save_orthogonal_sections_html(
        sections_fig,
        sections_path,
        ds,
        metric=settings.get('warped_metric', 'displacement'),
    )
    print(f'    saved {sections_path} ({sections_path.stat().st_size / (1024**2):.1f} MB)')
    del sections_fig
    gc.collect()

    warped_name = '11_Warped_Grid_2D.html'
    print(f'  building {warped_name} ...')
    warped_fig = make_warped_grid_figure(
        ds,
        plane=settings.get('warped_plane', 'XY'),
        center_index=settings.get('warped_slice_index', None),
        slab_um=settings.get('warped_slab_um', 0.0),
        grid_spacing_um=settings.get('warped_grid_spacing_um', 25.0),
        warp_scale=settings.get('warped_warp_scale', 3.0),
        metric=settings.get('warped_metric', 'displacement'),
        context=settings.get('warped_context', 'Baseline mask'),
    )
    warped_path = out_dir / warped_name
    save_plain_html(warped_fig, warped_path, warped_path.stem)
    print(f'    saved {warped_path} ({warped_path.stat().st_size / (1024**2):.1f} MB)')
    del warped_fig
    gc.collect()

    lattice_name = '12_Warped_Lattice_3D.html'
    print(f'  building {lattice_name} ...')
    lattice_fig = make_warped_lattice_3d_figure(
        ds,
        grid_spacing_um=settings.get('lattice_grid_spacing_um', 60.0),
        warp_scale=settings.get('lattice_warp_scale', 3.0),
        metric=settings.get('lattice_metric', 'displacement'),
        context=settings.get('lattice_context', 'Baseline vessels'),
        camera=camera,
    )
    lattice_path = out_dir / lattice_name
    save_html(lattice_fig, lattice_path, lattice_path.stem, sync_scenes=False)
    print(f'    saved {lattice_path} ({lattice_path.stat().st_size / (1024**2):.1f} MB)')
    del lattice_fig
    gc.collect()

    readme = f"""INTERACTIVE DISTANCE-MAPPING 3D VIEWER V{VERSION}

INPUT
Registration folder: {ds.reg_folder}
Baseline segmentation: {ds.baseline_path}
Target segmentation: {ds.target_path}
Raw TPM: {ds.raw_path or 'none'}
Rendering profile: {settings.get('render_profile', 'Safe (recommended)')}
Mesh step: {MESH_STEP}
Field points max: {MAX_FIELD_POINTS}
Vector points max: {MAX_CONE_POINTS}
Raw TPM points max: {MAX_RAW_POINTS}

GEOMETRY
{ds.info_text()}

DETECTED OUTPUTS
{ds.outputs.report()}

2D WARPED GRID FIGURE
Plane: {settings.get('warped_plane', 'XY')}
Field-slice index: {settings.get('warped_slice_index', 'middle')}
Slab thickness um: {settings.get('warped_slab_um', 0.0)}
Grid spacing um: {settings.get('warped_grid_spacing_um', 25.0)}
Warp exaggeration x: {settings.get('warped_warp_scale', 3.0)}
Colour metric: {settings.get('warped_metric', 'displacement')}
Context overlay: {settings.get('warped_context', 'Baseline mask')}

ORTHOGONAL 2D SECTION VIEWER
Three panels: XY, XZ and YZ.
Each panel has an in-browser slice slider and slice-number box.
Vessel contours can be toggled on/off.
The section metric follows the 2D colour metric selected at startup.

3D WARPED LATTICE FIGURE
Grid spacing um: {settings.get('lattice_grid_spacing_um', 60.0)}
Warp exaggeration x: {settings.get('lattice_warp_scale', 3.0)}
Colour metric: {settings.get('lattice_metric', 'displacement')}
Context overlay: {settings.get('lattice_context', 'Baseline vessels')}

IMPORTANT
The vessel mesh stays at full segmentation resolution.
The displacement and Jacobian maps stay at their native registration grid.
Surface colours are interpolated in physical space from the coarse field.
Displacement values remain in micrometres and are not rescaled by grid_step.
The warped-grid and warped-lattice figures are conceptual material-coordinate illustrations of how a reference grid/cage would deform under the estimated field.

HTML CONTROLS
Left drag: rotate
Mouse wheel: zoom
Right drag / shift-drag: pan
Legend: show/hide target, raw TPM, or coarse field
Plotly camera icon: export PNG

Keyboard
1 Oblique A
2 Top / XY
3 Front / XZ
4 Side / YZ
5 Oblique B
6 Opposite
7 Low oblique
8 High oblique
C Save camera to browser and download camera_state.json
V Restore saved camera
F Default oblique
R Auto-rotate
S Export PNG
"""
    (out_dir / '00_VIEWER_README.txt').write_text(readme, encoding='utf-8')

    print('\nDone.')
    print('Open the HTML files in Chrome or Edge.')
    print('Keyboard: 1-8 camera | C save camera | V restore | F reset | R rotate | S PNG')

    if first is not None:
        try:
            webbrowser.open(first.resolve().as_uri())
        except Exception:
            pass

# -----------------------------------------------------------------------------
# V5.9 EXTENSION: ORTHOGONAL WARPED-GRID + CLEARER 2D DIRECTION FIGURE
# -----------------------------------------------------------------------------

VERSION = "5.9-sections-warps-direction"


def _trace_xy_lines(X, Y, color="rgba(130,0,0,0.9)", width=1.4, name="grid", showlegend=False, dash=None):
    return go.Scatter(x=X, y=Y, mode="lines", line=dict(color=color, width=width, dash=dash),
                      name=name, showlegend=showlegend, hoverinfo="skip")


def _grid_polyline_arrays(X: np.ndarray, Y: np.ndarray):
    xs, ys = [], []
    for j in range(X.shape[0]):
        xs.extend(X[j, :].tolist() + [None])
        ys.extend(Y[j, :].tolist() + [None])
    for i in range(X.shape[1]):
        xs.extend(X[:, i].tolist() + [None])
        ys.extend(Y[:, i].tolist() + [None])
    return xs, ys


def _make_plane_grid_lines(info, grid_spacing_um: float, warp_scale: float):
    scalar2d = info["scalar2d"]
    u2d = info["u2d"]
    v2d = info["v2d"]
    fy, fx = info["field_spacing2d"]
    extent_x = scalar2d.shape[1] * float(fx)
    extent_y = scalar2d.shape[0] * float(fy)
    X_nodes = _grid_axis(extent_x, grid_spacing_um)
    Y_nodes = _grid_axis(extent_y, grid_spacing_um)
    X0, Y0 = np.meshgrid(X_nodes, Y_nodes)
    U = _sample_grid_from_plane(u2d, X0, Y0, (fy, fx))
    V = _sample_grid_from_plane(v2d, X0, Y0, (fy, fx))
    Xw = X0 + float(warp_scale) * U
    Yw = Y0 + float(warp_scale) * V
    return _grid_polyline_arrays(X0, Y0), _grid_polyline_arrays(Xw, Yw)


def make_orthogonal_warped_grid_figure(ds: DistanceMappingDataset, metric: str = "displacement", context: str = "Baseline mask", grid_spacing_um: float = 25.0, warp_scale: float = 3.0):
    fig = make_subplots(rows=1, cols=3, subplot_titles=("XY", "XZ", "YZ"), horizontal_spacing=0.06)
    infos = [
        _extract_warped_plane(ds, metric=metric, plane="XY", center_index=None, slab_um=0.0),
        _extract_warped_plane(ds, metric=metric, plane="XZ", center_index=None, slab_um=0.0),
        _extract_warped_plane(ds, metric=metric, plane="YZ", center_index=None, slab_um=0.0),
    ]
    if infos[0]["metric_kind"] == "jacobian":
        cmin, cmax = metric_limits(infos[0]["scalar2d"], "jacobian")
        colorscale, colorbar_title, zmid = "RdBu_r", "Jacobian J", 1.0
    else:
        cmin, cmax = metric_limits(infos[0]["scalar2d"], "displacement")
        colorscale, colorbar_title, zmid = "Viridis", "Displacement (um)", None

    for col, info in enumerate(infos, start=1):
        scalar2d = info["scalar2d"]
        fy, fx = info["field_spacing2d"]
        full_y_spacing, full_x_spacing = info["full_spacing2d"]
        x_field = np.arange(scalar2d.shape[1], dtype=np.float32) * float(fx)
        y_field = np.arange(scalar2d.shape[0], dtype=np.float32) * float(fy)
        fig.add_trace(go.Heatmap(
            z=scalar2d, x=x_field, y=y_field,
            colorscale=colorscale, zmin=cmin, zmax=cmax, zmid=zmid,
            colorbar=dict(title=colorbar_title, thickness=16, len=0.70, x=0.31) if col == 1 else None,
            showscale=(col == 1), opacity=0.65,
            hovertemplate=f"{info['x_label']}: %{{x:.1f}} um<br>{info['y_label']}: %{{y:.1f}} um<br>Value: %{{z:.4f}}<extra></extra>",
            name=f"{info['plane']} heatmap",
        ), row=1, col=col)
        if str(context).lower().startswith("baseline"):
            mask2d = info["mask2d"]
            fig.add_trace(go.Contour(
                z=mask2d.astype(np.uint8),
                x=np.arange(mask2d.shape[1], dtype=np.float32) * float(full_x_spacing),
                y=np.arange(mask2d.shape[0], dtype=np.float32) * float(full_y_spacing),
                contours=dict(start=0.5, end=0.5, size=1, coloring="lines"),
                line=dict(color="rgba(30,140,80,0.85)", width=1.0),
                showscale=False, hoverinfo="skip",
                name="Vessel contours", showlegend=(col == 1),
            ), row=1, col=col)
        else:
            fig.add_trace(go.Scatter(x=[], y=[], mode="lines", line=dict(color="rgba(30,140,80,0.85)", width=1.0), name="Vessel contours", showlegend=(col == 1), hoverinfo="skip"), row=1, col=col)
        (xr, yr), (xw, yw) = _make_plane_grid_lines(info, grid_spacing_um=grid_spacing_um, warp_scale=warp_scale)
        fig.add_trace(_trace_xy_lines(xr, yr, color="rgba(90,90,90,0.45)", width=1.0, name="Reference grid", showlegend=(col == 1), dash="dot"), row=1, col=col)
        fig.add_trace(_trace_xy_lines(xw, yw, color="rgba(140,20,20,0.92)", width=1.6, name="Warped grid", showlegend=(col == 1)), row=1, col=col)
        fig.update_xaxes(title_text=info["x_label"], showgrid=False, zeroline=False, constrain="domain", row=1, col=col)
        fig.update_yaxes(title_text=info["y_label"], showgrid=False, zeroline=False, scaleanchor=f"x{'' if col==1 else col}", scaleratio=1, row=1, col=col)
    fig.update_layout(
        title=dict(text=f"Orthogonal warped reference grids<br><sup>XY, XZ, and YZ | sliders move the slice independently for each plane | grid spacing {grid_spacing_um:g} um | warp exaggeration x{warp_scale:g}</sup>", x=0.5, xanchor="center"),
        width=1600, height=740, margin=dict(l=55, r=25, b=70, t=110), template="plotly_white",
        legend=dict(x=0.01, y=-0.14, orientation="h"),
    )
    return fig


def _downsample_arrow_slice(u2d: np.ndarray, v2d: np.ndarray, mag2d: np.ndarray, mask2d: np.ndarray, x_coords: np.ndarray, y_coords: np.ndarray, spacing_um: float, support_mask=None, scale_mult: float = 1.0):
    step_x = max(1, int(round(spacing_um / max(x_coords[1]-x_coords[0] if len(x_coords)>1 else spacing_um, 1e-6))))
    step_y = max(1, int(round(spacing_um / max(y_coords[1]-y_coords[0] if len(y_coords)>1 else spacing_um, 1e-6))))
    xs, ys = [], []
    finite = mag2d[np.isfinite(mag2d)]
    thresh = float(np.nanpercentile(finite, 60.0)) if finite.size else 0.0
    for j in range(0, u2d.shape[0], step_y):
        for i in range(0, u2d.shape[1], step_x):
            if support_mask is not None and not support_mask[j, i]:
                continue
            if mask2d[j, i] == 0 and float(mag2d[j, i]) < thresh:
                continue
            x0 = float(x_coords[i]); y0 = float(y_coords[j])
            du = float(u2d[j, i]) * scale_mult
            dv = float(v2d[j, i]) * scale_mult
            L = (du*du + dv*dv) ** 0.5
            if L < 1e-6:
                continue
            x1 = x0 + du; y1 = y0 + dv
            xs.extend([x0, x1, None]); ys.extend([y0, y1, None])
            ah = max(4.0, min(10.0, 0.35 * L))
            ux = du / L; uy = dv / L
            hx1 = x1 - ah * (0.84*ux + 0.55*uy)
            hy1 = y1 - ah * (0.84*uy - 0.55*ux)
            hx2 = x1 - ah * (0.84*ux - 0.55*uy)
            hy2 = y1 - ah * (0.84*uy + 0.55*ux)
            xs.extend([x1, hx1, None, x1, hx2, None]); ys.extend([y1, hy1, None, y1, hy2, None])
    return xs, ys


def make_direction_sections_figure(ds: DistanceMappingDataset, arrow_spacing_um: float = 25.0, arrow_scale: float = 7.0):
    mag = ds.magnitude().astype(np.float32, copy=False)
    mask = coarse_vessel_mask(ds).astype(np.uint8, copy=False)
    dist = coarse_vessel_distance_um(ds)
    dx, dy, dz = ds.components()
    nz, ny, nx = mag.shape
    fz, fy, fx = ds.field_spacing_zyx
    iz, iy, ix = nz // 2, ny // 2, nx // 2
    cmin, cmax = metric_limits(mag, "displacement")
    fig = make_subplots(rows=1, cols=3, subplot_titles=(f"XY | Z = {iz}", f"XZ | Y = {iy}", f"YZ | X = {ix}"), horizontal_spacing=0.06)
    x = np.arange(nx, dtype=np.float32) * fx
    y = np.arange(ny, dtype=np.float32) * fy
    z = np.arange(nz, dtype=np.float32) * fz

    fig.add_trace(go.Heatmap(z=mag[iz], x=x, y=y, colorscale="Greys", zmin=cmin, zmax=cmax, opacity=0.42,
                             colorbar=dict(title="Displacement (um)", thickness=16, len=0.70, x=0.31),
                             name="Magnitude XY", hovertemplate="X: %{x:.1f} um<br>Y: %{y:.1f} um<br>|u|: %{z:.4f} um<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Contour(z=mask[iz].astype(np.uint8), x=x, y=y, contours=dict(start=0.5, end=0.5, size=1, coloring="lines"), line=dict(color="rgba(50,175,95,0.95)", width=1.0), showscale=False, hoverinfo="skip", name="Vessel contours", showlegend=True), row=1, col=1)
    support_xy = dist[iz] <= ds.support_radius_um
    xs, ys = _downsample_arrow_slice(dx[iz], dy[iz], mag[iz], mask[iz], x, y, arrow_spacing_um, support_xy, scale_mult=arrow_scale)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(120,10,10,0.95)", width=1.35), name="Direction arrows", showlegend=True, hoverinfo="skip"), row=1, col=1)

    fig.add_trace(go.Heatmap(z=mag[:, iy, :], x=x, y=z, colorscale="Greys", zmin=cmin, zmax=cmax, opacity=0.42, showscale=False,
                             name="Magnitude XZ", hovertemplate="X: %{x:.1f} um<br>Z: %{y:.1f} um<br>|u|: %{z:.4f} um<extra></extra>"), row=1, col=2)
    fig.add_trace(go.Contour(z=mask[:, iy, :].astype(np.uint8), x=x, y=z, contours=dict(start=0.5, end=0.5, size=1, coloring="lines"), line=dict(color="rgba(50,175,95,0.95)", width=1.0), showscale=False, hoverinfo="skip", name="Vessel contours", showlegend=False), row=1, col=2)
    support_xz = dist[:, iy, :] <= ds.support_radius_um
    xs, ys = _downsample_arrow_slice(dx[:, iy, :], dz[:, iy, :], mag[:, iy, :], mask[:, iy, :], x, z, arrow_spacing_um, support_xz, scale_mult=arrow_scale)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(120,10,10,0.95)", width=1.35), name="Direction arrows", showlegend=False, hoverinfo="skip"), row=1, col=2)

    fig.add_trace(go.Heatmap(z=mag[:, :, ix], x=y, y=z, colorscale="Greys", zmin=cmin, zmax=cmax, opacity=0.42, showscale=False,
                             name="Magnitude YZ", hovertemplate="Y: %{x:.1f} um<br>Z: %{y:.1f} um<br>|u|: %{z:.4f} um<extra></extra>"), row=1, col=3)
    fig.add_trace(go.Contour(z=mask[:, :, ix].astype(np.uint8), x=y, y=z, contours=dict(start=0.5, end=0.5, size=1, coloring="lines"), line=dict(color="rgba(50,175,95,0.95)", width=1.0), showscale=False, hoverinfo="skip", name="Vessel contours", showlegend=False), row=1, col=3)
    support_yz = dist[:, :, ix] <= ds.support_radius_um
    xs, ys = _downsample_arrow_slice(dy[:, :, ix], dz[:, :, ix], mag[:, :, ix], mask[:, :, ix], y, z, arrow_spacing_um, support_yz, scale_mult=arrow_scale)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(120,10,10,0.95)", width=1.35), name="Direction arrows", showlegend=False, hoverinfo="skip"), row=1, col=3)

    for col in (1,2,3):
        fig.update_xaxes(showgrid=False, zeroline=False, constrain="domain", row=1, col=col)
    fig.update_yaxes(showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_yaxes(showgrid=False, zeroline=False, scaleanchor="x2", scaleratio=1, row=1, col=2)
    fig.update_yaxes(showgrid=False, zeroline=False, scaleanchor="x3", scaleratio=1, row=1, col=3)
    fig.update_xaxes(title_text="X (um)", row=1, col=1); fig.update_yaxes(title_text="Y (um)", row=1, col=1)
    fig.update_xaxes(title_text="X (um)", row=1, col=2); fig.update_yaxes(title_text="Z (um)", row=1, col=2)
    fig.update_xaxes(title_text="Y (um)", row=1, col=3); fig.update_yaxes(title_text="Z (um)", row=1, col=3)
    fig.update_layout(title=dict(text="Orthogonal displacement direction sections<br><sup>Arrows show in-plane direction | background shows displacement magnitude | sliders move the slice independently</sup>", x=0.5, xanchor="center"), width=1600, height=700, margin=dict(l=55, r=25, b=70, t=110), template="plotly_white", legend=dict(x=0.01, y=-0.14, orientation="h"))
    return fig


def save_direction_sections_html(fig: go.Figure, path: Path, ds: DistanceMappingDataset, arrow_spacing_um: float = 25.0, arrow_scale: float = 7.0):
    dx, dy, dz = ds.components()
    mag = ds.magnitude().astype(np.float32, copy=False)
    mask = coarse_vessel_mask(ds).astype(np.uint8, copy=False)
    dist = coarse_vessel_distance_um(ds).astype(np.float32, copy=False)
    nz, ny, nx = mag.shape
    fz, fy, fx = ds.field_spacing_zyx
    html = pio.to_html(fig, include_plotlyjs=True, full_html=True, config=common_config(path.stem))
    script = r"""
<style>
#dm-dir2d {position:fixed;right:12px;top:12px;z-index:10000;width:315px;background:rgba(255,255,255,.97);border:1px solid #bbb;border-radius:8px;padding:10px;font:12px/1.35 Arial,sans-serif;box-shadow:0 3px 14px rgba(0,0,0,.14)}
#dm-dir2d .title{font-weight:700;font-size:13px;margin-bottom:8px}#dm-dir2d .row{margin:9px 0;padding-top:7px;border-top:1px solid #ddd}#dm-dir2d label{display:block;font-weight:700;margin-bottom:4px}#dm-dir2d input[type=range]{width:100%}#dm-dir2d input[type=number]{width:74px}#dm-dir2d .controls{display:flex;gap:7px;align-items:center}#dm-dir2d .value{color:#555;margin-left:auto}#dm-dir2d .note{font-size:11px;color:#666;margin-top:8px}
</style>
<script>
(function(){
 const gd=document.querySelector('.plotly-graph-div'); if(!gd)return;
 const shape=__SHAPE__, spacing=__SPACING__, supportRadius=__SUPPORT__, arrowSpacing=__ARROW_SPACING__, arrowScale=__ARROW_SCALE__;
 function decodeF32(b64){const bin=atob(b64),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return new Float32Array(u.buffer,u.byteOffset,Math.floor(u.byteLength/4));}
 function decodeU8(b64){const bin=atob(b64),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return u;}
 const dx=decodeF32('__DX__'), dy=decodeF32('__DY__'), dz=decodeF32('__DZ__'), mag=decodeF32('__MAG__'), dist=decodeF32('__DIST__'), mask=decodeU8('__MASK__');
 const nz=shape[0],ny=shape[1],nx=shape[2],fz=spacing[0],fy=spacing[1],fx=spacing[2];
 const idx=(z,y,x)=>(z*ny+y)*nx+x;
 function planeXY(z,a){const out=new Array(ny);for(let y=0;y<ny;y++){const r=new Array(nx);for(let x=0;x<nx;x++)r[x]=a[idx(z,y,x)];out[y]=r;}return out;}
 function planeXZ(y,a){const out=new Array(nz);for(let z=0;z<nz;z++){const r=new Array(nx);for(let x=0;x<nx;x++)r[x]=a[idx(z,y,x)];out[z]=r;}return out;}
 function planeYZ(x,a){const out=new Array(nz);for(let z=0;z<nz;z++){const r=new Array(ny);for(let y=0;y<ny;y++)r[y]=a[idx(z,y,x)];out[z]=r;}return out;}
 function clamp(v,max){v=Math.round(Number(v));if(!Number.isFinite(v))v=0;return Math.max(0,Math.min(max,v));}
 function sync(id,v,um){const r=document.getElementById(id+'-range'),n=document.getElementById(id+'-num'),t=document.getElementById(id+'-value');if(r)r.value=v;if(n)n.value=v;if(t)t.textContent=um+' um';}
 function percentilePlane(arr2d,p){ let vals=[]; for(let r=0;r<arr2d.length;r++){ for(let c=0;c<arr2d[r].length;c++){ const v=arr2d[r][c]; if(Number.isFinite(v)) vals.push(v);} } if(vals.length===0) return 0; vals.sort((a,b)=>a-b); const ii=Math.max(0,Math.min(vals.length-1,Math.floor((p/100)*(vals.length-1)))); return vals[ii]; }
 function pushArrow(xs,ys,x0,y0,du,dv){ const L=Math.hypot(du,dv); if(L<1e-6) return; const x1=x0+du, y1=y0+dv; xs.push(x0,x1,null); ys.push(y0,y1,null); const ah=Math.max(4,Math.min(10,0.35*L)); const ux=du/L, uy=dv/L; const hx1=x1-ah*(0.84*ux+0.55*uy), hy1=y1-ah*(0.84*uy-0.55*ux); const hx2=x1-ah*(0.84*ux-0.55*uy), hy2=y1-ah*(0.84*uy+0.55*ux); xs.push(x1,hx1,null,x1,hx2,null); ys.push(y1,hy1,null,y1,hy2,null); }
 function makeArrows(plane, slice){ let xs=[], ys=[]; if(plane==='xy'){ const stepI=Math.max(1,Math.round(arrowSpacing/fx)), stepJ=Math.max(1,Math.round(arrowSpacing/fy)), thr=percentilePlane(planeXY(slice,mag),60); for(let j=0;j<ny;j+=stepJ){ for(let i=0;i<nx;i+=stepI){ const k=idx(slice,j,i); if(dist[k]>supportRadius) continue; if(mask[k]===0 && mag[k]<thr) continue; pushArrow(xs,ys,i*fx,j*fy,dx[k]*arrowScale,dy[k]*arrowScale);} } }
   else if(plane==='xz'){ const stepI=Math.max(1,Math.round(arrowSpacing/fx)), stepJ=Math.max(1,Math.round(arrowSpacing/fz)), thr=percentilePlane(planeXZ(slice,mag),60); for(let j=0;j<nz;j+=stepJ){ for(let i=0;i<nx;i+=stepI){ const k=idx(j,slice,i); if(dist[k]>supportRadius) continue; if(mask[k]===0 && mag[k]<thr) continue; pushArrow(xs,ys,i*fx,j*fz,dx[k]*arrowScale,dz[k]*arrowScale);} } }
   else { const stepI=Math.max(1,Math.round(arrowSpacing/fy)), stepJ=Math.max(1,Math.round(arrowSpacing/fz)), thr=percentilePlane(planeYZ(slice,mag),60); for(let j=0;j<nz;j+=stepJ){ for(let i=0;i<ny;i+=stepI){ const k=idx(j,i,slice); if(dist[k]>supportRadius) continue; if(mask[k]===0 && mag[k]<thr) continue; pushArrow(xs,ys,i*fy,j*fz,dy[k]*arrowScale,dz[k]*arrowScale);} } }
   return [xs,ys]; }
 function setXY(v){ v=clamp(v,nz-1); Plotly.restyle(gd,{z:[planeXY(v,mag)]},[0]); Plotly.restyle(gd,{z:[planeXY(v,mask)]},[1]); const arr=makeArrows('xy',v); Plotly.restyle(gd,{x:[arr[0]], y:[arr[1]]},[2]); Plotly.relayout(gd,{'annotations[0].text':`XY | Z = ${v} (${(v*fz).toFixed(1)} um)`}); sync('xy',v,(v*fz).toFixed(1)); }
 function setXZ(v){ v=clamp(v,ny-1); Plotly.restyle(gd,{z:[planeXZ(v,mag)]},[3]); Plotly.restyle(gd,{z:[planeXZ(v,mask)]},[4]); const arr=makeArrows('xz',v); Plotly.restyle(gd,{x:[arr[0]], y:[arr[1]]},[5]); Plotly.relayout(gd,{'annotations[1].text':`XZ | Y = ${v} (${(v*fy).toFixed(1)} um)`}); sync('xz',v,(v*fy).toFixed(1)); }
 function setYZ(v){ v=clamp(v,nx-1); Plotly.restyle(gd,{z:[planeYZ(v,mag)]},[6]); Plotly.restyle(gd,{z:[planeYZ(v,mask)]},[7]); const arr=makeArrows('yz',v); Plotly.restyle(gd,{x:[arr[0]], y:[arr[1]]},[8]); Plotly.relayout(gd,{'annotations[2].text':`YZ | X = ${v} (${(v*fx).toFixed(1)} um)`}); sync('yz',v,(v*fx).toFixed(1)); }
 function addRow(parent,id,label,max,start,setter){const d=document.createElement('div');d.className='row';const l=document.createElement('label');l.textContent=label;d.appendChild(l);const c=document.createElement('div');c.className='controls';const r=document.createElement('input');r.type='range';r.id=id+'-range';r.min=0;r.max=max;r.step=1;r.value=start;const n=document.createElement('input');n.type='number';n.id=id+'-num';n.min=0;n.max=max;n.step=1;n.value=start;const val=document.createElement('span');val.id=id+'-value';val.className='value';c.appendChild(r);c.appendChild(n);c.appendChild(val);d.appendChild(c);r.addEventListener('input',()=>setter(r.value));n.addEventListener('change',()=>setter(n.value));parent.appendChild(d);setter(start);}
 const p=document.createElement('div');p.id='dm-dir2d';const t=document.createElement('div');t.className='title';t.textContent='Direction-section controls';p.appendChild(t); addRow(p,'xy','XY: choose Z slice',nz-1,Math.floor(nz/2),setXY); addRow(p,'xz','XZ: choose Y slice',ny-1,Math.floor(ny/2),setXZ); addRow(p,'yz','YZ: choose X slice',nx-1,Math.floor(nx/2),setYZ); const rr=document.createElement('div');rr.className='row'; const cb=document.createElement('input');cb.type='checkbox';cb.checked=true; const lab=document.createElement('span');lab.textContent=' Show vessel contours'; rr.appendChild(cb); rr.appendChild(lab); cb.addEventListener('change',()=>Plotly.restyle(gd,{visible:cb.checked},[1,4,7])); p.appendChild(rr); const note=document.createElement('div');note.className='note';note.textContent='Arrows show in-plane direction only. They are sampled from supported field locations near vessels.'; p.appendChild(note); document.body.appendChild(p);
})();
</script>
"""
    html = html.replace('</body>', script.replace('__SHAPE__', json.dumps([nz,ny,nx])).replace('__SPACING__', json.dumps([float(fz),float(fy),float(fx)])).replace('__SUPPORT__', json.dumps(float(ds.support_radius_um))).replace('__ARROW_SPACING__', json.dumps(float(arrow_spacing_um))).replace('__ARROW_SCALE__', json.dumps(float(arrow_scale))).replace('__DX__', _b64_array(dx.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DY__', _b64_array(dy.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DZ__', _b64_array(dz.astype('<f4',copy=False), np.dtype('<f4'))).replace('__MAG__', _b64_array(mag.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DIST__', _b64_array(dist.astype('<f4',copy=False), np.dtype('<f4'))).replace('__MASK__', _b64_array(mask, np.uint8)) + '</body>')
    path.write_text(html, encoding='utf-8')


def save_orthogonal_warped_grid_html(fig: go.Figure, path: Path, ds: DistanceMappingDataset, metric: str = 'displacement', context: str = 'Baseline mask', grid_spacing_um: float = 25.0, warp_scale: float = 3.0, slab_um: float = 0.0):
    dx, dy, dz = ds.components()
    mask = ds.baseline_mask.astype(np.uint8, copy=False)
    scalar = ds.smoothed_jacobian().astype(np.float32, copy=False) if str(metric).lower().startswith('jac') else ds.magnitude().astype(np.float32, copy=False)
    html = pio.to_html(fig, include_plotlyjs=True, full_html=True, config=common_config(path.stem))
    nz, ny, nx = scalar.shape
    fz, fy, fx = ds.field_spacing_zyx
    sz, sy, sx = ds.spacing_zyx
    script = r"""
<style>
#dm-warped2d {position:fixed;right:12px;top:12px;z-index:10000;width:325px;background:rgba(255,255,255,.97);border:1px solid #bbb;border-radius:8px;padding:10px;font:12px/1.35 Arial,sans-serif;box-shadow:0 3px 14px rgba(0,0,0,.14)}
#dm-warped2d .title{font-weight:700;font-size:13px;margin-bottom:8px}#dm-warped2d .row{margin:9px 0;padding-top:7px;border-top:1px solid #ddd}#dm-warped2d label{display:block;font-weight:700;margin-bottom:4px}#dm-warped2d input[type=range]{width:100%}#dm-warped2d input[type=number]{width:74px}#dm-warped2d .controls{display:flex;gap:7px;align-items:center}#dm-warped2d .value{color:#555;margin-left:auto}#dm-warped2d .note{font-size:11px;color:#666;margin-top:8px}
</style>
<script>
(function(){
 const gd=document.querySelector('.plotly-graph-div'); if(!gd)return;
 const shape=__SHAPE__, fieldSpacing=__FSPACING__, fullSpacing=__SPACING__, gridSpacing=__GRID_SPACING__, warpScale=__WARP_SCALE__, slabUM=__SLAB__, gridStep=__GRID_STEP__;
 function decodeF32(b64){const bin=atob(b64),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return new Float32Array(u.buffer,u.byteOffset,Math.floor(u.byteLength/4));}
 function decodeU8(b64){const bin=atob(b64),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return u;}
 const scalar=decodeF32('__SCALAR__'), dx=decodeF32('__DX__'), dy=decodeF32('__DY__'), dz=decodeF32('__DZ__'), mask=decodeU8('__MASK__');
 const nz=shape[0],ny=shape[1],nx=shape[2],fz=fieldSpacing[0],fy=fieldSpacing[1],fx=fieldSpacing[2], sz=fullSpacing[0], sy=fullSpacing[1], sx=fullSpacing[2];
 const mid=[Math.floor(nz/2),Math.floor(ny/2),Math.floor(nx/2)], zLenFull=__FULL_SHAPE__[0], yLenFull=__FULL_SHAPE__[1], xLenFull=__FULL_SHAPE__[2];
 const idx=(z,y,x)=>(z*ny+y)*nx+x;
 function clamp(v,max){v=Math.round(Number(v));if(!Number.isFinite(v))v=0;return Math.max(0,Math.min(max,v));}
 function sync(id,v,um){const r=document.getElementById(id+'-range'),n=document.getElementById(id+'-num'),t=document.getElementById(id+'-value');if(r)r.value=v;if(n)n.value=v;if(t)t.textContent=um+' um';}
 function meanPlane(arr,plane,center,half){ if(plane==='xy'){let out=new Array(ny);for(let y=0;y<ny;y++){let row=new Array(nx);for(let x=0;x<nx;x++){let acc=0,c=0;for(let z=Math.max(0,center-half);z<=Math.min(nz-1,center+half);z++){acc+=arr[idx(z,y,x)];c++;}row[x]=acc/c;} out[y]=row;} return out; } if(plane==='xz'){let out=new Array(nz);for(let z=0;z<nz;z++){let row=new Array(nx);for(let x=0;x<nx;x++){let acc=0,c=0;for(let y=Math.max(0,center-half);y<=Math.min(ny-1,center+half);y++){acc+=arr[idx(z,y,x)];c++;}row[x]=acc/c;} out[z]=row;} return out; } let out=new Array(nz);for(let z=0;z<nz;z++){let row=new Array(ny);for(let y=0;y<ny;y++){let acc=0,c=0;for(let x=Math.max(0,center-half);x<=Math.min(nx-1,center+half);x++){acc+=arr[idx(z,y,x)];c++;}row[y]=acc/c;} out[z]=row;} return out; }
 function maxMask(plane,center,half){ if(plane==='xy'){let out=new Array(yLenFull);for(let y=0;y<yLenFull;y++){let row=new Array(xLenFull);for(let x=0;x<xLenFull;x++){let m=0;for(let z=Math.max(0,center-half);z<=Math.min(zLenFull-1,center+half);z++) m=Math.max(m, mask[(z*yLenFull+y)*xLenFull+x]); row[x]=m;} out[y]=row;} return out;} if(plane==='xz'){let out=new Array(zLenFull);for(let z=0;z<zLenFull;z++){let row=new Array(xLenFull);for(let x=0;x<xLenFull;x++){let m=0;for(let y=Math.max(0,center-half);y<=Math.min(yLenFull-1,center+half);y++) m=Math.max(m, mask[(z*yLenFull+y)*xLenFull+x]); row[x]=m;} out[z]=row;} return out;} let out=new Array(zLenFull);for(let z=0;z<zLenFull;z++){let row=new Array(yLenFull);for(let y=0;y<yLenFull;y++){let m=0;for(let x=Math.max(0,center-half);x<=Math.min(xLenFull-1,center+half);x++) m=Math.max(m, mask[(z*yLenFull+y)*xLenFull+x]); row[y]=m;} out[z]=row;} return out; }
 function interp2d(arr2d, xIdx, yIdx){ const h=arr2d.length, w=arr2d[0].length; let x=Math.max(0,Math.min(w-1,xIdx)), y=Math.max(0,Math.min(h-1,yIdx)); let x0=Math.floor(x), y0=Math.floor(y), x1=Math.min(w-1,x0+1), y1=Math.min(h-1,y0+1); let tx=x-x0, ty=y-y0; return (1-tx)*(1-ty)*arr2d[y0][x0] + tx*(1-ty)*arr2d[y0][x1] + (1-tx)*ty*arr2d[y1][x0] + tx*ty*arr2d[y1][x1]; }
 function gridAxis(maxExtent,spacing){ let a=[]; for(let v=0; v<=maxExtent+1e-6; v+=spacing) a.push(v); if(a[a.length-1] < maxExtent) a.push(maxExtent); if(a.length===1) a.push(maxExtent); return a; }
 function buildGrid(plane,center){ const half=Math.max(0,Math.round((slabUM/(plane==='xy'?fz:(plane==='xz'?fy:fx)))/2)); const scalar2d=meanPlane(scalar,plane,center,half); let u2d,v2d,mx,my,contour,contourX,contourY; if(plane==='xy'){u2d=meanPlane(dx,'xy',center,half); v2d=meanPlane(dy,'xy',center,half); mx=scalar2d[0].length*fx; my=scalar2d.length*fy; contour=maxMask('xy',Math.min(zLenFull-1,center*gridStep),Math.max(0,Math.round((slabUM/sz)/2))); contourX=Array.from({length:xLenFull},(_,i)=>i*sx); contourY=Array.from({length:yLenFull},(_,i)=>i*sy);} else if(plane==='xz'){u2d=meanPlane(dx,'xz',center,half); v2d=meanPlane(dz,'xz',center,half); mx=scalar2d[0].length*fx; my=scalar2d.length*fz; contour=maxMask('xz',Math.min(yLenFull-1,center*gridStep),Math.max(0,Math.round((slabUM/sy)/2))); contourX=Array.from({length:xLenFull},(_,i)=>i*sx); contourY=Array.from({length:zLenFull},(_,i)=>i*sz);} else {u2d=meanPlane(dy,'yz',center,half); v2d=meanPlane(dz,'yz',center,half); mx=scalar2d[0].length*fy; my=scalar2d.length*fz; contour=maxMask('yz',Math.min(xLenFull-1,center*gridStep),Math.max(0,Math.round((slabUM/sx)/2))); contourX=Array.from({length:yLenFull},(_,i)=>i*sy); contourY=Array.from({length:zLenFull},(_,i)=>i*sz);} const Xnodes=gridAxis(mx,gridSpacing), Ynodes=gridAxis(my,gridSpacing); let xr=[],yr=[],xw=[],yw=[]; for(let j=0;j<Ynodes.length;j++){ let xsR=[],ysR=[],xsW=[],ysW=[]; for(let i=0;i<Xnodes.length;i++){ const x0=Xnodes[i], y0=Ynodes[j], xIdx=x0/(plane==='yz'?fy:fx), yIdx=y0/(plane==='xy'?fy:fz); const u=interp2d(u2d,xIdx,yIdx), v=interp2d(v2d,xIdx,yIdx); xsR.push(x0); ysR.push(y0); xsW.push(x0+warpScale*u); ysW.push(y0+warpScale*v);} xr.push(...xsR,null); yr.push(...ysR,null); xw.push(...xsW,null); yw.push(...ysW,null);} for(let i=0;i<Xnodes.length;i++){ let xsR=[],ysR=[],xsW=[],ysW=[]; for(let j=0;j<Ynodes.length;j++){ const x0=Xnodes[i], y0=Ynodes[j], xIdx=x0/(plane==='yz'?fy:fx), yIdx=y0/(plane==='xy'?fy:fz); const u=interp2d(u2d,xIdx,yIdx), v=interp2d(v2d,xIdx,yIdx); xsR.push(x0); ysR.push(y0); xsW.push(x0+warpScale*u); ysW.push(y0+warpScale*v);} xr.push(...xsR,null); yr.push(...ysR,null); xw.push(...xsW,null); yw.push(...ysW,null);} return {scalar2d,contour,contourX,contourY,xr,yr,xw,yw}; }
 function setPlane(which,val){ if(which==='xy'){val=clamp(val,nz-1); const g=buildGrid('xy',val); Plotly.restyle(gd,{z:[g.scalar2d]},[0]); Plotly.restyle(gd,{z:[g.contour],x:[g.contourX],y:[g.contourY]},[1]); Plotly.restyle(gd,{x:[g.xr],y:[g.yr]},[2]); Plotly.restyle(gd,{x:[g.xw],y:[g.yw]},[3]); Plotly.relayout(gd,{'annotations[0].text':`XY | Z = ${val} (${(val*fz).toFixed(1)} um)`}); sync('xy',val,(val*fz).toFixed(1)); } else if(which==='xz'){val=clamp(val,ny-1); const g=buildGrid('xz',val); Plotly.restyle(gd,{z:[g.scalar2d]},[4]); Plotly.restyle(gd,{z:[g.contour],x:[g.contourX],y:[g.contourY]},[5]); Plotly.restyle(gd,{x:[g.xr],y:[g.yr]},[6]); Plotly.restyle(gd,{x:[g.xw],y:[g.yw]},[7]); Plotly.relayout(gd,{'annotations[1].text':`XZ | Y = ${val} (${(val*fy).toFixed(1)} um)`}); sync('xz',val,(val*fy).toFixed(1)); } else {val=clamp(val,nx-1); const g=buildGrid('yz',val); Plotly.restyle(gd,{z:[g.scalar2d]},[8]); Plotly.restyle(gd,{z:[g.contour],x:[g.contourX],y:[g.contourY]},[9]); Plotly.restyle(gd,{x:[g.xr],y:[g.yr]},[10]); Plotly.restyle(gd,{x:[g.xw],y:[g.yw]},[11]); Plotly.relayout(gd,{'annotations[2].text':`YZ | X = ${val} (${(val*fx).toFixed(1)} um)`}); sync('yz',val,(val*fx).toFixed(1)); } }
 function addRow(parent,id,label,max,start,setter){const d=document.createElement('div');d.className='row';const l=document.createElement('label');l.textContent=label;d.appendChild(l);const c=document.createElement('div');c.className='controls';const r=document.createElement('input');r.type='range';r.id=id+'-range';r.min=0;r.max=max;r.step=1;r.value=start;const n=document.createElement('input');n.type='number';n.id=id+'-num';n.min=0;n.max=max;n.step=1;n.value=start;const val=document.createElement('span');val.id=id+'-value';val.className='value';c.appendChild(r);c.appendChild(n);c.appendChild(val);d.appendChild(c);r.addEventListener('input',()=>setter(r.value));n.addEventListener('change',()=>setter(n.value));parent.appendChild(d);setter(start);}
 const p=document.createElement('div');p.id='dm-warped2d'; const t=document.createElement('div');t.className='title';t.textContent='Warped-grid section controls'; p.appendChild(t); addRow(p,'xy','XY: choose Z slice',nz-1,mid[0],(v)=>setPlane('xy',v)); addRow(p,'xz','XZ: choose Y slice',ny-1,mid[1],(v)=>setPlane('xz',v)); addRow(p,'yz','YZ: choose X slice',nx-1,mid[2],(v)=>setPlane('yz',v)); const rr=document.createElement('div');rr.className='row'; const cb=document.createElement('input');cb.type='checkbox';cb.checked=true; const lab=document.createElement('span');lab.textContent=' Show vessel contours'; rr.appendChild(cb); rr.appendChild(lab); cb.addEventListener('change',()=>Plotly.restyle(gd,{visible:cb.checked},[1,5,9])); p.appendChild(rr); const note=document.createElement('div');note.className='note'; note.textContent='Dark red lines are the warped reference grid. Dotted gray lines are the undeformed grid.'; p.appendChild(note); document.body.appendChild(p);
})();
</script>
"""
    html = html.replace('</body>', script.replace('__SHAPE__', json.dumps([nz,ny,nx])).replace('__FULL_SHAPE__', json.dumps(list(mask.shape))).replace('__FSPACING__', json.dumps([float(fz),float(fy),float(fx)])).replace('__SPACING__', json.dumps([float(sz),float(sy),float(sx)])).replace('__GRID_SPACING__', json.dumps(float(grid_spacing_um))).replace('__WARP_SCALE__', json.dumps(float(warp_scale))).replace('__SLAB__', json.dumps(float(slab_um))).replace('__GRID_STEP__', json.dumps(int(ds.grid_step))).replace('__SCALAR__', _b64_array(scalar.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DX__', _b64_array(dx.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DY__', _b64_array(dy.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DZ__', _b64_array(dz.astype('<f4',copy=False), np.dtype('<f4'))).replace('__MASK__', _b64_array(mask, np.uint8)) + '</body>')
    path.write_text(html, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Interactive 3D viewer for distance-mapping registration outputs.')
    parser.add_argument('--folder', default=None, help='Optional registration output folder to pre-fill in the dialog.')
    args = parser.parse_args()
    print(f'INTERACTIVE DISTANCE-MAPPING 3D VIEWER - VERSION {VERSION}')
    settings = open_start_dialog(args.folder)
    configure_render_profile(settings.get('render_profile', 'Safe (recommended)'))
    ds = DistanceMappingDataset(
        reg_folder=settings['reg_folder'], baseline_path=settings['baseline_seg'], target_path=settings['target_seg'], raw_path=settings['raw_tpm'],
        spacing_zyx=settings['spacing_zyx'], grid_step=settings['grid_step'], vessel_label=settings['vessel_label'], axis_order=settings['axis_order'],
        support_radius_um=settings['support_radius_um'], jac_sigma_um=settings['jac_sigma_um'], scale_bar_um=settings['scale_bar_um'], raw_opacity=settings['raw_opacity'],
    )
    print('\nDetected registration outputs:\n' + ds.outputs.report())
    ds.validate()
    print('\nGeometry:\n' + ds.info_text())
    camera = load_camera_json(settings['camera_json'])
    out_dir = ds.reg_folder / 'interactive_distance_mapping_v5_9'
    out_dir.mkdir(parents=True, exist_ok=True)
    mag = ds.magnitude(); jac = ds.jacobian(); jac_smooth = ds.smoothed_jacobian()
    figure_jobs = [
        ('01_Anatomy_3D.html', lambda: make_anatomy_figure(ds, camera), False),
        ('02_Displacement_Magnitude_3D.html', lambda: make_scalar_figure(ds, mag, 'displacement', 'Residual non-rigid displacement magnitude', 'Vessel surface colour is sampled from the native coarse distance-registration field', camera), False),
        ('03_Displacement_Direction_3D.html', lambda: make_direction_figure(ds, camera), False),
        ('04_Jacobian_Raw_3D.html', lambda: make_scalar_figure(ds, jac, 'jacobian', 'Raw Jacobian determinant', 'J < 1 compression | J = 1 no local volume change | J > 1 expansion', camera), False),
        ('05_Jacobian_Smoothed_3D.html', lambda: make_scalar_figure(ds, jac_smooth, 'jacobian', f'Smoothed Jacobian determinant, sigma={ds.jac_sigma_um:g} um', 'Gaussian smoothing is performed in physical units on the native registration grid', camera), False),
        ('06_Deformation_Demo_3D.html', lambda: make_deformation_demo(ds, camera), False),
        ('07_Displacement_Comparison.html', lambda: make_displacement_comparison(ds, camera), True),
        ('08_Jacobian_Comparison.html', lambda: make_jacobian_comparison(ds, camera), True),
    ]
    print('\nCreating interactive HTML files sequentially:')
    first = None
    for name, builder, sync in figure_jobs:
        print(f'  building {name} ...')
        fig = builder(); path = out_dir / name
        save_html(fig, path, path.stem, sync_scenes=sync)
        print(f'    saved {path} ({path.stat().st_size / (1024**2):.1f} MB)')
        if first is None: first = path
        if settings['make_video'] and name == '06_Deformation_Demo_3D.html':
            video_path = out_dir / '06b_Deformation_Demo_360.mp4'
            print(f'\nRendering optional video: {video_path}')
            ok = export_360_mp4(fig, video_path)
            print('  video complete' if ok else '  video skipped/failed; see warning above')
        del fig; gc.collect()
    dir2d_name = '09_Displacement_Direction_Sections_2D.html'
    print(f'  building {dir2d_name} ...')
    arrow_spacing = max(20.0, float(settings.get('warped_grid_spacing_um', 25.0)))
    dir2d_fig = make_direction_sections_figure(ds, arrow_spacing_um=arrow_spacing, arrow_scale=7.0)
    dir2d_path = out_dir / dir2d_name
    save_direction_sections_html(dir2d_fig, dir2d_path, ds, arrow_spacing_um=arrow_spacing, arrow_scale=7.0)
    print(f'    saved {dir2d_path} ({dir2d_path.stat().st_size / (1024**2):.1f} MB)')
    del dir2d_fig; gc.collect()
    sections_name = '10_Orthogonal_Sections_2D.html'
    print(f'  building {sections_name} ...')
    sections_fig = make_orthogonal_sections_figure(ds, metric=settings.get('warped_metric', 'displacement'))
    sections_path = out_dir / sections_name
    save_orthogonal_sections_html(sections_fig, sections_path, ds, settings.get('warped_metric', 'displacement'))
    print(f'    saved {sections_path} ({sections_path.stat().st_size / (1024**2):.1f} MB)')
    del sections_fig; gc.collect()
    warped_name = '11_Warped_Grid_2D.html'
    print(f'  building {warped_name} ...')
    warped_fig = make_orthogonal_warped_grid_figure(ds, metric=settings.get('warped_metric', 'displacement'), context=settings.get('warped_context', 'Baseline mask'), grid_spacing_um=settings.get('warped_grid_spacing_um', 25.0), warp_scale=settings.get('warped_warp_scale', 3.0))
    warped_path = out_dir / warped_name
    save_orthogonal_warped_grid_html(warped_fig, warped_path, ds, metric=settings.get('warped_metric', 'displacement'), context=settings.get('warped_context', 'Baseline mask'), grid_spacing_um=settings.get('warped_grid_spacing_um', 25.0), warp_scale=settings.get('warped_warp_scale', 3.0), slab_um=settings.get('warped_slab_um', 0.0))
    print(f'    saved {warped_path} ({warped_path.stat().st_size / (1024**2):.1f} MB)')
    del warped_fig; gc.collect()
    lattice_name = '12_Warped_Lattice_3D.html'
    print(f'  building {lattice_name} ...')
    lattice_fig = make_warped_lattice_3d_figure(ds, grid_spacing_um=settings.get('lattice_grid_spacing_um', 60.0), warp_scale=settings.get('lattice_warp_scale', 3.0), metric=settings.get('lattice_metric', 'displacement'), context=settings.get('lattice_context', 'Baseline vessels'), camera=camera)
    lattice_path = out_dir / lattice_name
    save_html(lattice_fig, lattice_path, lattice_path.stem, sync_scenes=False)
    print(f'    saved {lattice_path} ({lattice_path.stat().st_size / (1024**2):.1f} MB)')
    (out_dir / '00_VIEWER_README.txt').write_text(f"INTERACTIVE DISTANCE-MAPPING 3D VIEWER V{VERSION}\n\nNEW IN V5.9\n09_Displacement_Direction_Sections_2D.html = clearer XY/XZ/YZ in-plane arrow figure with sliders.\n11_Warped_Grid_2D.html = orthogonal XY/XZ/YZ warped grids with sliders.\n", encoding='utf-8')
    print('\nDone.')
    print('Open the HTML files in Chrome or Edge.')
    print('New: 09_Displacement_Direction_Sections_2D.html and 11_Warped_Grid_2D.html both have independent XY/XZ/YZ sliders.')
    if first is not None:
        try: webbrowser.open(first.resolve().as_uri())
        except Exception: pass

# -----------------------------------------------------------------------------
# V5.9.1 EXTENSION: FLIPS FOR WARPED GRID + CLEARER 3D DIRECTION ARROWS
# -----------------------------------------------------------------------------

VERSION = "5.9.1-flips-clear-3d-arrows"


def line_arrow_trace_3d(ds: DistanceMappingDataset, visible=True, scene="scene", name="Residual displacement arrows", scale_mult: float = 7.0, color: str = "rgba(125,15,15,0.92)"):
    dx, dy, dz = ds.components()
    mag = ds.magnitude()
    candidates = supported_flat_indices(ds, mag)
    keep = sample_indices_preserve_extremes(mag, candidates, max(600, min(MAX_CONE_POINTS, 1200)))
    X, Y, Z = field_coordinates_xyz_selected(ds, keep)
    U = dx.ravel()[keep].astype(np.float32)
    V = dy.ravel()[keep].astype(np.float32)
    W = dz.ravel()[keep].astype(np.float32)
    flat_mag = mag.ravel()[keep].astype(np.float32)
    dist = coarse_vessel_distance_um(ds).ravel()[keep].astype(np.float32)
    xs, ys, zs = [], [], []
    cd = []
    for x0, y0, z0, u, v, w, m, d in zip(X, Y, Z, U, V, W, flat_mag, dist):
        du, dv, dw = float(u * scale_mult), float(v * scale_mult), float(w * scale_mult)
        L = (du * du + dv * dv + dw * dw) ** 0.5
        if L < 1e-6:
            continue
        x1, y1, z1 = float(x0 + du), float(y0 + dv), float(z0 + dw)
        xs.extend([float(x0), x1, None])
        ys.extend([float(y0), y1, None])
        zs.extend([float(z0), z1, None])
        cd.extend([[m, d, float(u), float(v), float(w)], [m, d, float(u), float(v), float(w)], [np.nan, np.nan, np.nan, np.nan, np.nan]])
        ux, uy, uz = du / L, dv / L, dw / L
        ax, ay, az = (0.0, 0.0, 1.0) if abs(uz) < 0.85 else (0.0, 1.0, 0.0)
        px, py, pz = uy * az - uz * ay, uz * ax - ux * az, ux * ay - uy * ax
        pL = max((px * px + py * py + pz * pz) ** 0.5, 1e-8)
        px, py, pz = px / pL, py / pL, pz / pL
        qx, qy, qz = uy * pz - uz * py, uz * px - ux * pz, ux * py - uy * px
        ah = max(4.0, min(10.0, 0.32 * L))
        back = 0.82
        side = 0.42
        for sgn in (-1.0, 1.0):
            hx = x1 - ah * (back * ux + sgn * side * px)
            hy = y1 - ah * (back * uy + sgn * side * py)
            hz = z1 - ah * (back * uz + sgn * side * pz)
            xs.extend([x1, hx, None])
            ys.extend([y1, hy, None])
            zs.extend([z1, hz, None])
            cd.extend([[m, d, float(u), float(v), float(w)], [m, d, float(u), float(v), float(w)], [np.nan, np.nan, np.nan, np.nan, np.nan]])
        hx = x1 - ah * (back * ux + side * qx)
        hy = y1 - ah * (back * uy + side * qy)
        hz = z1 - ah * (back * uz + side * qz)
        xs.extend([x1, hx, None])
        ys.extend([y1, hy, None])
        zs.extend([z1, hz, None])
        cd.extend([[m, d, float(u), float(v), float(w)], [m, d, float(u), float(v), float(w)], [np.nan, np.nan, np.nan, np.nan, np.nan]])
    return go.Scatter3d(
        x=xs, y=ys, z=zs,
        scene=scene, mode="lines", name=name, visible=visible,
        line=dict(color=color, width=5),
        customdata=np.asarray(cd, dtype=np.float32),
        hovertemplate=(
            "X: %{x:.1f} um<br>Y: %{y:.1f} um<br>Z: %{z:.1f} um<br>"
            "|u|: %{customdata[0]:.4f} um<br>"
            "u_x: %{customdata[2]:.4f} um<br>u_y: %{customdata[3]:.4f} um<br>u_z: %{customdata[4]:.4f} um<br>"
            "Nearest vessel: %{customdata[1]:.1f} um<extra></extra>"
        ),
    )


def make_direction_figure(ds: DistanceMappingDataset, camera):
    fig = go.Figure()
    base = baseline_mesh_trace(ds, opacity=0.18, visible=True)
    base.color = "rgb(180,180,180)"
    fig.add_trace(base)
    fig.add_trace(line_arrow_trace_3d(ds, visible=True, scale_mult=7.0))
    tgt = target_mesh_trace(ds, opacity=0.14, visible="legendonly")
    fig.add_trace(tgt)
    raw = raw_tpm_trace(ds)
    if raw is not None:
        raw.visible = "legendonly"
        fig.add_trace(raw)
    fig.add_trace(bounding_box_trace(ds))
    fig.add_trace(scale_bar_trace(ds))
    fig.update_layout(
        title=dict(
            text=(
                "Residual non-rigid displacement direction"
                "<br><sup>3D line arrows show vector direction and relative amplitude; baseline vessels are faint for context"
                f"<br>{dimensions_subtitle(ds)}</sup>"
            ), x=0.5, xanchor="center"
        ),
        scene=scene_layout(ds, camera),
        width=FIGURE_WIDTH, height=FIGURE_HEIGHT,
        margin=dict(l=0, r=25, b=0, t=140),
        legend=dict(x=0.01, y=0.01, xanchor="left", yanchor="bottom"),
        updatemenus=[camera_menu("scene")],
    )
    return fig


def make_deformation_demo(ds: DistanceMappingDataset, camera):
    fig = go.Figure()
    base = baseline_mesh_trace(ds, opacity=0.34, visible=True, name="Baseline / fixed vessels")
    base.color = "rgb(175,175,175)"
    fig.add_trace(base)
    tgt = target_mesh_trace(ds, opacity=0.20, visible="legendonly")
    fig.add_trace(tgt)
    fig.add_trace(line_arrow_trace_3d(ds, visible=True, scale_mult=7.0))
    if ds.raw_path is not None:
        raw = raw_tpm_trace(ds)
        if raw is not None:
            raw.visible = "legendonly"
            fig.add_trace(raw)
    fig.add_trace(bounding_box_trace(ds))
    fig.add_trace(scale_bar_trace(ds))
    fig.update_layout(
        title=dict(
            text=(
                "Deformation demonstration"
                "<br><sup>Baseline vessels with clear 3D direction arrows; optional target and raw TPM are hidden by default"
                f"<br>{dimensions_subtitle(ds)}</sup>"
            ), x=0.5, xanchor="center"
        ),
        scene=scene_layout(ds, camera),
        width=FIGURE_WIDTH, height=FIGURE_HEIGHT,
        margin=dict(l=0, r=25, b=0, t=140),
        legend=dict(x=0.01, y=0.01, xanchor="left", yanchor="bottom"),
        updatemenus=[camera_menu("scene")],
    )
    return fig


def make_displacement_comparison(ds: DistanceMappingDataset, camera):
    mag = ds.magnitude()
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=("Magnitude on vessel surface", "Direction arrows"),
        horizontal_spacing=0.02,
    )
    surf = scalar_surface_trace(ds, mag, "displacement", "Residual displacement magnitude")
    surf.colorbar.x = 0.455
    surf.colorbar.len = 0.60
    fig.add_trace(surf, row=1, col=1)
    base = baseline_mesh_trace(ds, opacity=0.18, visible=True)
    fig.add_trace(_trace_copy(base, "scene2"), row=1, col=2)
    arr = line_arrow_trace_3d(ds, scene="scene2", visible=True, scale_mult=7.0)
    fig.add_trace(arr, row=1, col=2)
    for scene_name, col in [("scene", 1), ("scene2", 2)]:
        fig.add_trace(_trace_copy(bounding_box_trace(ds), scene_name), row=1, col=col)
        fig.add_trace(_trace_copy(scale_bar_trace(ds), scene_name), row=1, col=col)
    fig.update_layout(
        title=dict(text=f"Residual non-rigid displacement<br><sup>{dimensions_subtitle(ds)}</sup>", x=0.5, xanchor="center"),
        scene=scene_layout(ds, camera), scene2=scene_layout(ds, camera),
        width=1500, height=870,
        margin=dict(l=0, r=25, b=0, t=120),
        legend=dict(x=0.01, y=0.01, xanchor="left", yanchor="bottom"),
        updatemenus=[camera_menu("scene"), camera_menu("scene2")],
    )
    return fig


def save_direction_sections_html(fig: go.Figure, path: Path, ds: DistanceMappingDataset, arrow_spacing_um: float = 25.0, arrow_scale: float = 7.0):
    dx, dy, dz = ds.components()
    mag = ds.magnitude().astype(np.float32, copy=False)
    mask = coarse_vessel_mask(ds).astype(np.uint8, copy=False)
    dist = coarse_vessel_distance_um(ds).astype(np.float32, copy=False)
    nz, ny, nx = mag.shape
    fz, fy, fx = ds.field_spacing_zyx
    html = pio.to_html(fig, include_plotlyjs=True, full_html=True, config=common_config(path.stem))
    script = r'''
<style>
#dm-dir2d {position:fixed;right:12px;top:12px;z-index:10000;width:330px;background:rgba(255,255,255,.97);border:1px solid #bbb;border-radius:8px;padding:10px;font:12px/1.35 Arial,sans-serif;box-shadow:0 3px 14px rgba(0,0,0,.14)}
#dm-dir2d .title{font-weight:700;font-size:13px;margin-bottom:8px}#dm-dir2d .row{margin:9px 0;padding-top:7px;border-top:1px solid #ddd}#dm-dir2d label{display:block;font-weight:700;margin-bottom:4px}#dm-dir2d input[type=range]{width:100%}#dm-dir2d input[type=number]{width:74px}#dm-dir2d .controls{display:flex;gap:7px;align-items:center;flex-wrap:wrap}#dm-dir2d .value{color:#555;margin-left:auto}#dm-dir2d .note{font-size:11px;color:#666;margin-top:8px}
</style>
<script>
(function(){
 const gd=document.querySelector('.plotly-graph-div'); if(!gd)return;
 const shape=__SHAPE__, spacing=__SPACING__, supportRadius=__SUPPORT__, arrowSpacing=__ARROW_SPACING__, arrowScale=__ARROW_SCALE__;
 function decodeF32(b64){const bin=atob(b64),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return new Float32Array(u.buffer,u.byteOffset,Math.floor(u.byteLength/4));}
 function decodeU8(b64){const bin=atob(b64),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return u;}
 const dx=decodeF32('__DX__'), dy=decodeF32('__DY__'), dz=decodeF32('__DZ__'), mag=decodeF32('__MAG__'), dist=decodeF32('__DIST__'), mask=decodeU8('__MASK__');
 const nz=shape[0],ny=shape[1],nx=shape[2],fz=spacing[0],fy=spacing[1],fx=spacing[2];
 const idx=(z,y,x)=>(z*ny+y)*nx+x;
 function planeXY(z,a){const out=new Array(ny);for(let y=0;y<ny;y++){const r=new Array(nx);for(let x=0;x<nx;x++)r[x]=a[idx(z,y,x)];out[y]=r;}return out;}
 function planeXZ(y,a){const out=new Array(nz);for(let z=0;z<nz;z++){const r=new Array(nx);for(let x=0;x<nx;x++)r[x]=a[idx(z,y,x)];out[z]=r;}return out;}
 function planeYZ(x,a){const out=new Array(nz);for(let z=0;z<nz;z++){const r=new Array(ny);for(let y=0;y<ny;y++)r[y]=a[idx(z,y,x)];out[z]=r;}return out;}
 function clamp(v,max){v=Math.round(Number(v));if(!Number.isFinite(v))v=0;return Math.max(0,Math.min(max,v));}
 function sync(id,v,um){const r=document.getElementById(id+'-range'),n=document.getElementById(id+'-num'),t=document.getElementById(id+'-value');if(r)r.value=v;if(n)n.value=v;if(t)t.textContent=um+' um';}
 function percentilePlane(arr2d,p){ let vals=[]; for(let r=0;r<arr2d.length;r++){ for(let c=0;c<arr2d[r].length;c++){ const v=arr2d[r][c]; if(Number.isFinite(v)) vals.push(v);} } if(vals.length===0) return 0; vals.sort((a,b)=>a-b); const ii=Math.max(0,Math.min(vals.length-1,Math.floor((p/100)*(vals.length-1)))); return vals[ii]; }
 function pushArrow(xs,ys,x0,y0,du,dv){ const L=Math.hypot(du,dv); if(L<1e-6) return; const x1=x0+du, y1=y0+dv; xs.push(x0,x1,null); ys.push(y0,y1,null); const ah=Math.max(4,Math.min(10,0.35*L)); const ux=du/L, uy=dv/L; const hx1=x1-ah*(0.84*ux+0.55*uy), hy1=y1-ah*(0.84*uy-0.55*ux); const hx2=x1-ah*(0.84*ux-0.55*uy), hy2=y1-ah*(0.84*uy+0.55*ux); xs.push(x1,hx1,null,x1,hx2,null); ys.push(y1,hy1,null,y1,hy2,null); }
 function makeArrows(plane, slice){ let xs=[], ys=[]; if(plane==='xy'){ const stepI=Math.max(1,Math.round(arrowSpacing/fx)), stepJ=Math.max(1,Math.round(arrowSpacing/fy)), thr=percentilePlane(planeXY(slice,mag),60); for(let j=0;j<ny;j+=stepJ){ for(let i=0;i<nx;i+=stepI){ const k=idx(slice,j,i); if(dist[k]>supportRadius) continue; if(mask[k]===0 && mag[k]<thr) continue; pushArrow(xs,ys,i*fx,j*fy,dx[k]*arrowScale,dy[k]*arrowScale);} } }
   else if(plane==='xz'){ const stepI=Math.max(1,Math.round(arrowSpacing/fx)), stepJ=Math.max(1,Math.round(arrowSpacing/fz)), thr=percentilePlane(planeXZ(slice,mag),60); for(let j=0;j<nz;j+=stepJ){ for(let i=0;i<nx;i+=stepI){ const k=idx(j,slice,i); if(dist[k]>supportRadius) continue; if(mask[k]===0 && mag[k]<thr) continue; pushArrow(xs,ys,i*fx,j*fz,dx[k]*arrowScale,dz[k]*arrowScale);} } }
   else { const stepI=Math.max(1,Math.round(arrowSpacing/fy)), stepJ=Math.max(1,Math.round(arrowSpacing/fz)), thr=percentilePlane(planeYZ(slice,mag),60); for(let j=0;j<nz;j+=stepJ){ for(let i=0;i<ny;i+=stepI){ const k=idx(j,i,slice); if(dist[k]>supportRadius) continue; if(mask[k]===0 && mag[k]<thr) continue; pushArrow(xs,ys,i*fy,j*fz,dy[k]*arrowScale,dz[k]*arrowScale);} } }
   return [xs,ys]; }
 function applyFlips(){
   const fxr=document.getElementById('flip-x').checked ? 'reversed' : true;
   const fyr=document.getElementById('flip-y').checked ? 'reversed' : true;
   const fzr=document.getElementById('flip-z').checked ? 'reversed' : true;
   Plotly.relayout(gd, {'xaxis.autorange':fxr, 'xaxis2.autorange':fxr, 'yaxis.autorange':fyr, 'xaxis3.autorange':fyr, 'yaxis2.autorange':fzr, 'yaxis3.autorange':fzr});
 }
 function setXY(v){ v=clamp(v,nz-1); Plotly.restyle(gd,{z:[planeXY(v,mag)]},[0]); Plotly.restyle(gd,{z:[planeXY(v,mask)]},[1]); const arr=makeArrows('xy',v); Plotly.restyle(gd,{x:[arr[0]], y:[arr[1]]},[2]); Plotly.relayout(gd,{'annotations[0].text':`XY | Z = ${v} (${(v*fz).toFixed(1)} um)`}); sync('xy',v,(v*fz).toFixed(1)); }
 function setXZ(v){ v=clamp(v,ny-1); Plotly.restyle(gd,{z:[planeXZ(v,mag)]},[3]); Plotly.restyle(gd,{z:[planeXZ(v,mask)]},[4]); const arr=makeArrows('xz',v); Plotly.restyle(gd,{x:[arr[0]], y:[arr[1]]},[5]); Plotly.relayout(gd,{'annotations[1].text':`XZ | Y = ${v} (${(v*fy).toFixed(1)} um)`}); sync('xz',v,(v*fy).toFixed(1)); }
 function setYZ(v){ v=clamp(v,nx-1); Plotly.restyle(gd,{z:[planeYZ(v,mag)]},[6]); Plotly.restyle(gd,{z:[planeYZ(v,mask)]},[7]); const arr=makeArrows('yz',v); Plotly.restyle(gd,{x:[arr[0]], y:[arr[1]]},[8]); Plotly.relayout(gd,{'annotations[2].text':`YZ | X = ${v} (${(v*fx).toFixed(1)} um)`}); sync('yz',v,(v*fx).toFixed(1)); }
 function addRow(parent,id,label,max,start,setter){const d=document.createElement('div');d.className='row';const l=document.createElement('label');l.textContent=label;d.appendChild(l);const c=document.createElement('div');c.className='controls';const r=document.createElement('input');r.type='range';r.id=id+'-range';r.min=0;r.max=max;r.step=1;r.value=start;const n=document.createElement('input');n.type='number';n.id=id+'-num';n.min=0;n.max=max;n.step=1;n.value=start;const val=document.createElement('span');val.id=id+'-value';val.className='value';c.appendChild(r);c.appendChild(n);c.appendChild(val);d.appendChild(c);r.addEventListener('input',()=>setter(r.value));n.addEventListener('change',()=>setter(n.value));parent.appendChild(d);setter(start);}
 const p=document.createElement('div');p.id='dm-dir2d';const t=document.createElement('div');t.className='title';t.textContent='Direction-section controls';p.appendChild(t); addRow(p,'xy','XY: choose Z slice',nz-1,Math.floor(nz/2),setXY); addRow(p,'xz','XZ: choose Y slice',ny-1,Math.floor(ny/2),setXZ); addRow(p,'yz','YZ: choose X slice',nx-1,Math.floor(nx/2),setYZ); const rr=document.createElement('div');rr.className='row'; rr.innerHTML='<div class="controls"><label><input id="flip-x" type="checkbox"> Flip X</label><label><input id="flip-y" type="checkbox"> Flip Y</label><label><input id="flip-z" type="checkbox"> Flip Z</label></div>'; p.appendChild(rr); rr.querySelectorAll('input').forEach(el=>el.addEventListener('change',applyFlips)); const rr2=document.createElement('div');rr2.className='row'; const cb=document.createElement('input');cb.type='checkbox';cb.checked=true; const lab=document.createElement('span');lab.textContent=' Show vessel contours'; rr2.appendChild(cb); rr2.appendChild(lab); cb.addEventListener('change',()=>Plotly.restyle(gd,{visible:cb.checked},[1,4,7])); p.appendChild(rr2); const note=document.createElement('div');note.className='note';note.textContent='Arrows show in-plane direction only. They are sampled from supported field locations near vessels.'; p.appendChild(note); document.body.appendChild(p); applyFlips();
})();
</script>
'''
    html = html.replace('</body>', script.replace('__SHAPE__', json.dumps([nz,ny,nx])).replace('__SPACING__', json.dumps([float(fz),float(fy),float(fx)])).replace('__SUPPORT__', json.dumps(float(ds.support_radius_um))).replace('__ARROW_SPACING__', json.dumps(float(arrow_spacing_um))).replace('__ARROW_SCALE__', json.dumps(float(arrow_scale))).replace('__DX__', _b64_array(dx.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DY__', _b64_array(dy.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DZ__', _b64_array(dz.astype('<f4',copy=False), np.dtype('<f4'))).replace('__MAG__', _b64_array(mag.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DIST__', _b64_array(dist.astype('<f4',copy=False), np.dtype('<f4'))).replace('__MASK__', _b64_array(mask, np.uint8)) + '</body>')
    path.write_text(html, encoding='utf-8')


def save_orthogonal_warped_grid_html(fig: go.Figure, path: Path, ds: DistanceMappingDataset, metric: str = 'displacement', context: str = 'Baseline mask', grid_spacing_um: float = 25.0, warp_scale: float = 3.0, slab_um: float = 0.0):
    dx, dy, dz = ds.components()
    mask = ds.baseline_mask.astype(np.uint8, copy=False)
    scalar = ds.smoothed_jacobian().astype(np.float32, copy=False) if str(metric).lower().startswith('jac') else ds.magnitude().astype(np.float32, copy=False)
    html = pio.to_html(fig, include_plotlyjs=True, full_html=True, config=common_config(path.stem))
    nz, ny, nx = scalar.shape
    fz, fy, fx = ds.field_spacing_zyx
    sz, sy, sx = ds.spacing_zyx
    script = r'''
<style>
#dm-warped2d {position:fixed;right:12px;top:12px;z-index:10000;width:335px;background:rgba(255,255,255,.97);border:1px solid #bbb;border-radius:8px;padding:10px;font:12px/1.35 Arial,sans-serif;box-shadow:0 3px 14px rgba(0,0,0,.14)}
#dm-warped2d .title{font-weight:700;font-size:13px;margin-bottom:8px}#dm-warped2d .row{margin:9px 0;padding-top:7px;border-top:1px solid #ddd}#dm-warped2d label{display:block;font-weight:700;margin-bottom:4px}#dm-warped2d input[type=range]{width:100%}#dm-warped2d input[type=number]{width:74px}#dm-warped2d .controls{display:flex;gap:7px;align-items:center;flex-wrap:wrap}#dm-warped2d .value{color:#555;margin-left:auto}#dm-warped2d .note{font-size:11px;color:#666;margin-top:8px}
</style>
<script>
(function(){
 const gd=document.querySelector('.plotly-graph-div'); if(!gd)return;
 const shape=__SHAPE__, fieldSpacing=__FSPACING__, fullSpacing=__SPACING__, gridSpacing=__GRID_SPACING__, warpScale=__WARP_SCALE__, slabUM=__SLAB__, gridStep=__GRID_STEP__;
 function decodeF32(b64){const bin=atob(b64),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return new Float32Array(u.buffer,u.byteOffset,Math.floor(u.byteLength/4));}
 function decodeU8(b64){const bin=atob(b64),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);return u;}
 const scalar=decodeF32('__SCALAR__'), dx=decodeF32('__DX__'), dy=decodeF32('__DY__'), dz=decodeF32('__DZ__'), mask=decodeU8('__MASK__');
 const nz=shape[0],ny=shape[1],nx=shape[2],fz=fieldSpacing[0],fy=fieldSpacing[1],fx=fieldSpacing[2], sz=fullSpacing[0], sy=fullSpacing[1], sx=fullSpacing[2];
 const mid=[Math.floor(nz/2),Math.floor(ny/2),Math.floor(nx/2)], zLenFull=__FULL_SHAPE__[0], yLenFull=__FULL_SHAPE__[1], xLenFull=__FULL_SHAPE__[2];
 const idx=(z,y,x)=>(z*ny+y)*nx+x;
 function clamp(v,max){v=Math.round(Number(v));if(!Number.isFinite(v))v=0;return Math.max(0,Math.min(max,v));}
 function sync(id,v,um){const r=document.getElementById(id+'-range'),n=document.getElementById(id+'-num'),t=document.getElementById(id+'-value');if(r)r.value=v;if(n)n.value=v;if(t)t.textContent=um+' um';}
 function meanPlane(arr,plane,center,half){ if(plane==='xy'){let out=new Array(ny);for(let y=0;y<ny;y++){let row=new Array(nx);for(let x=0;x<nx;x++){let acc=0,c=0;for(let z=Math.max(0,center-half);z<=Math.min(nz-1,center+half);z++){acc+=arr[idx(z,y,x)];c++;}row[x]=acc/c;} out[y]=row;} return out; } if(plane==='xz'){let out=new Array(nz);for(let z=0;z<nz;z++){let row=new Array(nx);for(let x=0;x<nx;x++){let acc=0,c=0;for(let y=Math.max(0,center-half);y<=Math.min(ny-1,center+half);y++){acc+=arr[idx(z,y,x)];c++;}row[x]=acc/c;} out[z]=row;} return out; } let out=new Array(nz);for(let z=0;z<nz;z++){let row=new Array(ny);for(let y=0;y<ny;y++){let acc=0,c=0;for(let x=Math.max(0,center-half);x<=Math.min(nx-1,center+half);x++){acc+=arr[idx(z,y,x)];c++;}row[y]=acc/c;} out[z]=row;} return out; }
 function maxMask(plane,center,half){ if(plane==='xy'){let out=new Array(yLenFull);for(let y=0;y<yLenFull;y++){let row=new Array(xLenFull);for(let x=0;x<xLenFull;x++){let m=0;for(let z=Math.max(0,center-half);z<=Math.min(zLenFull-1,center+half);z++) m=Math.max(m, mask[(z*yLenFull+y)*xLenFull+x]); row[x]=m;} out[y]=row;} return out;} if(plane==='xz'){let out=new Array(zLenFull);for(let z=0;z<zLenFull;z++){let row=new Array(xLenFull);for(let x=0;x<xLenFull;x++){let m=0;for(let y=Math.max(0,center-half);y<=Math.min(yLenFull-1,center+half);y++) m=Math.max(m, mask[(z*yLenFull+y)*xLenFull+x]); row[x]=m;} out[z]=row;} return out;} let out=new Array(zLenFull);for(let z=0;z<zLenFull;z++){let row=new Array(yLenFull);for(let y=0;y<yLenFull;y++){let m=0;for(let x=Math.max(0,center-half);x<=Math.min(xLenFull-1,center+half);x++) m=Math.max(m, mask[(z*yLenFull+y)*xLenFull+x]); row[y]=m;} out[z]=row;} return out; }
 function interp2d(arr2d, xIdx, yIdx){ const h=arr2d.length, w=arr2d[0].length; let x=Math.max(0,Math.min(w-1,xIdx)), y=Math.max(0,Math.min(h-1,yIdx)); let x0=Math.floor(x), y0=Math.floor(y), x1=Math.min(w-1,x0+1), y1=Math.min(h-1,y0+1); let tx=x-x0, ty=y-y0; return (1-tx)*(1-ty)*arr2d[y0][x0] + tx*(1-ty)*arr2d[y0][x1] + (1-tx)*ty*arr2d[y1][x0] + tx*ty*arr2d[y1][x1]; }
 function gridAxis(maxExtent,spacing){ let a=[]; for(let v=0; v<=maxExtent+1e-6; v+=spacing) a.push(v); if(a[a.length-1] < maxExtent) a.push(maxExtent); if(a.length===1) a.push(maxExtent); return a; }
 function buildGrid(plane,center){ const half=Math.max(0,Math.round((slabUM/(plane==='xy'?fz:(plane==='xz'?fy:fx)))/2)); const scalar2d=meanPlane(scalar,plane,center,half); let u2d,v2d,mx,my,contour,contourX,contourY; if(plane==='xy'){u2d=meanPlane(dx,'xy',center,half); v2d=meanPlane(dy,'xy',center,half); mx=scalar2d[0].length*fx; my=scalar2d.length*fy; contour=maxMask('xy',Math.min(zLenFull-1,center*gridStep),Math.max(0,Math.round((slabUM/sz)/2))); contourX=Array.from({length:xLenFull},(_,i)=>i*sx); contourY=Array.from({length:yLenFull},(_,i)=>i*sy);} else if(plane==='xz'){u2d=meanPlane(dx,'xz',center,half); v2d=meanPlane(dz,'xz',center,half); mx=scalar2d[0].length*fx; my=scalar2d.length*fz; contour=maxMask('xz',Math.min(yLenFull-1,center*gridStep),Math.max(0,Math.round((slabUM/sy)/2))); contourX=Array.from({length:xLenFull},(_,i)=>i*sx); contourY=Array.from({length:zLenFull},(_,i)=>i*sz);} else {u2d=meanPlane(dy,'yz',center,half); v2d=meanPlane(dz,'yz',center,half); mx=scalar2d[0].length*fy; my=scalar2d.length*fz; contour=maxMask('yz',Math.min(xLenFull-1,center*gridStep),Math.max(0,Math.round((slabUM/sx)/2))); contourX=Array.from({length:yLenFull},(_,i)=>i*sy); contourY=Array.from({length:zLenFull},(_,i)=>i*sz);} const Xnodes=gridAxis(mx,gridSpacing), Ynodes=gridAxis(my,gridSpacing); let xr=[],yr=[],xw=[],yw=[]; for(let j=0;j<Ynodes.length;j++){ let xsR=[],ysR=[],xsW=[],ysW=[]; for(let i=0;i<Xnodes.length;i++){ const x0=Xnodes[i], y0=Ynodes[j], xIdx=x0/(plane==='yz'?fy:fx), yIdx=y0/(plane==='xy'?fy:fz); const u=interp2d(u2d,xIdx,yIdx), v=interp2d(v2d,xIdx,yIdx); xsR.push(x0); ysR.push(y0); xsW.push(x0+warpScale*u); ysW.push(y0+warpScale*v);} xr.push(...xsR,null); yr.push(...ysR,null); xw.push(...xsW,null); yw.push(...ysW,null);} for(let i=0;i<Xnodes.length;i++){ let xsR=[],ysR=[],xsW=[],ysW=[]; for(let j=0;j<Ynodes.length;j++){ const x0=Xnodes[i], y0=Ynodes[j], xIdx=x0/(plane==='yz'?fy:fx), yIdx=y0/(plane==='xy'?fy:fz); const u=interp2d(u2d,xIdx,yIdx), v=interp2d(v2d,xIdx,yIdx); xsR.push(x0); ysR.push(y0); xsW.push(x0+warpScale*u); ysW.push(y0+warpScale*v);} xr.push(...xsR,null); yr.push(...ysR,null); xw.push(...xsW,null); yw.push(...ysW,null);} return {scalar2d,contour,contourX,contourY,xr,yr,xw,yw}; }
 function applyFlips(){
   const fxr=document.getElementById('flip-x').checked ? 'reversed' : true;
   const fyr=document.getElementById('flip-y').checked ? 'reversed' : true;
   const fzr=document.getElementById('flip-z').checked ? 'reversed' : true;
   Plotly.relayout(gd, {'xaxis.autorange':fxr, 'xaxis2.autorange':fxr, 'yaxis.autorange':fyr, 'xaxis3.autorange':fyr, 'yaxis2.autorange':fzr, 'yaxis3.autorange':fzr});
 }
 function setPlane(which,val){ if(which==='xy'){val=clamp(val,nz-1); const g=buildGrid('xy',val); Plotly.restyle(gd,{z:[g.scalar2d]},[0]); Plotly.restyle(gd,{z:[g.contour],x:[g.contourX],y:[g.contourY]},[1]); Plotly.restyle(gd,{x:[g.xr],y:[g.yr]},[2]); Plotly.restyle(gd,{x:[g.xw],y:[g.yw]},[3]); Plotly.relayout(gd,{'annotations[0].text':`XY | Z = ${val} (${(val*fz).toFixed(1)} um)`}); sync('xy',val,(val*fz).toFixed(1)); } else if(which==='xz'){val=clamp(val,ny-1); const g=buildGrid('xz',val); Plotly.restyle(gd,{z:[g.scalar2d]},[4]); Plotly.restyle(gd,{z:[g.contour],x:[g.contourX],y:[g.contourY]},[5]); Plotly.restyle(gd,{x:[g.xr],y:[g.yr]},[6]); Plotly.restyle(gd,{x:[g.xw],y:[g.yw]},[7]); Plotly.relayout(gd,{'annotations[1].text':`XZ | Y = ${val} (${(val*fy).toFixed(1)} um)`}); sync('xz',val,(val*fy).toFixed(1)); } else {val=clamp(val,nx-1); const g=buildGrid('yz',val); Plotly.restyle(gd,{z:[g.scalar2d]},[8]); Plotly.restyle(gd,{z:[g.contour],x:[g.contourX],y:[g.contourY]},[9]); Plotly.restyle(gd,{x:[g.xr],y:[g.yr]},[10]); Plotly.restyle(gd,{x:[g.xw],y:[g.yw]},[11]); Plotly.relayout(gd,{'annotations[2].text':`YZ | X = ${val} (${(val*fx).toFixed(1)} um)`}); sync('yz',val,(val*fx).toFixed(1)); } }
 function addRow(parent,id,label,max,start,setter){const d=document.createElement('div');d.className='row';const l=document.createElement('label');l.textContent=label;d.appendChild(l);const c=document.createElement('div');c.className='controls';const r=document.createElement('input');r.type='range';r.id=id+'-range';r.min=0;r.max=max;r.step=1;r.value=start;const n=document.createElement('input');n.type='number';n.id=id+'-num';n.min=0;n.max=max;n.step=1;n.value=start;const val=document.createElement('span');val.id=id+'-value';val.className='value';c.appendChild(r);c.appendChild(n);c.appendChild(val);d.appendChild(c);r.addEventListener('input',()=>setter(r.value));n.addEventListener('change',()=>setter(n.value));parent.appendChild(d);setter(start);}
 const p=document.createElement('div');p.id='dm-warped2d'; const t=document.createElement('div');t.className='title';t.textContent='Warped-grid section controls'; p.appendChild(t); addRow(p,'xy','XY: choose Z slice',nz-1,mid[0],(v)=>setPlane('xy',v)); addRow(p,'xz','XZ: choose Y slice',ny-1,mid[1],(v)=>setPlane('xz',v)); addRow(p,'yz','YZ: choose X slice',nx-1,mid[2],(v)=>setPlane('yz',v)); const rr=document.createElement('div');rr.className='row'; rr.innerHTML='<div class="controls"><label><input id="flip-x" type="checkbox"> Flip X</label><label><input id="flip-y" type="checkbox"> Flip Y</label><label><input id="flip-z" type="checkbox"> Flip Z</label></div>'; p.appendChild(rr); rr.querySelectorAll('input').forEach(el=>el.addEventListener('change',applyFlips)); const rr2=document.createElement('div');rr2.className='row'; const cb=document.createElement('input');cb.type='checkbox';cb.checked=true; const lab=document.createElement('span');lab.textContent=' Show vessel contours'; rr2.appendChild(cb); rr2.appendChild(lab); cb.addEventListener('change',()=>Plotly.restyle(gd,{visible:cb.checked},[1,5,9])); p.appendChild(rr2); const note=document.createElement('div');note.className='note'; note.textContent='Dark red lines are the warped reference grid. Dotted gray lines are the undeformed grid.'; p.appendChild(note); document.body.appendChild(p); applyFlips();
})();
</script>
'''
    html = html.replace('</body>', script.replace('__SHAPE__', json.dumps([nz,ny,nx])).replace('__FULL_SHAPE__', json.dumps(list(mask.shape))).replace('__FSPACING__', json.dumps([float(fz),float(fy),float(fx)])).replace('__SPACING__', json.dumps([float(sz),float(sy),float(sx)])).replace('__GRID_SPACING__', json.dumps(float(grid_spacing_um))).replace('__WARP_SCALE__', json.dumps(float(warp_scale))).replace('__SLAB__', json.dumps(float(slab_um))).replace('__GRID_STEP__', json.dumps(int(ds.grid_step))).replace('__SCALAR__', _b64_array(scalar.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DX__', _b64_array(dx.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DY__', _b64_array(dy.astype('<f4',copy=False), np.dtype('<f4'))).replace('__DZ__', _b64_array(dz.astype('<f4',copy=False), np.dtype('<f4'))).replace('__MASK__', _b64_array(mask, np.uint8)) + '</body>')
    path.write_text(html, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Interactive 3D viewer for distance-mapping registration outputs.')
    parser.add_argument('--folder', default=None, help='Optional registration output folder to pre-fill in the dialog.')
    args = parser.parse_args()
    print(f'INTERACTIVE DISTANCE-MAPPING 3D VIEWER - VERSION {VERSION}')
    settings = open_start_dialog(args.folder)
    configure_render_profile(settings.get('render_profile', 'Safe (recommended)'))
    ds = DistanceMappingDataset(
        reg_folder=settings['reg_folder'], baseline_path=settings['baseline_seg'], target_path=settings['target_seg'], raw_path=settings['raw_tpm'],
        spacing_zyx=settings['spacing_zyx'], grid_step=settings['grid_step'], vessel_label=settings['vessel_label'], axis_order=settings['axis_order'],
        support_radius_um=settings['support_radius_um'], jac_sigma_um=settings['jac_sigma_um'], scale_bar_um=settings['scale_bar_um'], raw_opacity=settings['raw_opacity'],
    )
    print('\nDetected registration outputs:\n' + ds.outputs.report())
    ds.validate()
    print('\nGeometry:\n' + ds.info_text())
    camera = load_camera_json(settings['camera_json'])
    out_dir = ds.reg_folder / 'interactive_distance_mapping_v5_9_1'
    out_dir.mkdir(parents=True, exist_ok=True)
    mag = ds.magnitude(); jac = ds.jacobian(); jac_smooth = ds.smoothed_jacobian()
    figure_jobs = [
        ('01_Anatomy_3D.html', lambda: make_anatomy_figure(ds, camera), False),
        ('02_Displacement_Magnitude_3D.html', lambda: make_scalar_figure(ds, mag, 'displacement', 'Residual non-rigid displacement magnitude', 'Vessel surface colour is sampled from the native coarse distance-registration field', camera), False),
        ('03_Displacement_Direction_3D.html', lambda: make_direction_figure(ds, camera), False),
        ('04_Jacobian_Raw_3D.html', lambda: make_scalar_figure(ds, jac, 'jacobian', 'Raw Jacobian determinant', 'J < 1 compression | J = 1 no local volume change | J > 1 expansion', camera), False),
        ('05_Jacobian_Smoothed_3D.html', lambda: make_scalar_figure(ds, jac_smooth, 'jacobian', f'Smoothed Jacobian determinant, sigma={ds.jac_sigma_um:g} um', 'Gaussian smoothing is performed in physical units on the native registration grid', camera), False),
        ('06_Deformation_Demo_3D.html', lambda: make_deformation_demo(ds, camera), False),
        ('07_Displacement_Comparison.html', lambda: make_displacement_comparison(ds, camera), True),
        ('08_Jacobian_Comparison.html', lambda: make_jacobian_comparison(ds, camera), True),
    ]
    print('\nCreating interactive HTML files sequentially:')
    first = None
    for name, builder, sync in figure_jobs:
        print(f'  building {name} ...')
        fig = builder(); path = out_dir / name
        save_html(fig, path, path.stem, sync_scenes=sync)
        print(f'    saved {path} ({path.stat().st_size / (1024**2):.1f} MB)')
        if first is None:
            first = path
        if settings['make_video'] and name == '06_Deformation_Demo_3D.html':
            video_path = out_dir / '06b_Deformation_Demo_360.mp4'
            print(f'\nRendering optional video: {video_path}')
            ok = export_360_mp4(fig, video_path)
            print('  video complete' if ok else '  video skipped/failed; see warning above')
        del fig
        gc.collect()
    arrow_spacing = max(20.0, float(settings.get('warped_grid_spacing_um', 25.0)))
    dir2d_name = '09_Displacement_Direction_Sections_2D.html'
    print(f'  building {dir2d_name} ...')
    dir2d_fig = make_direction_sections_figure(ds, arrow_spacing_um=arrow_spacing, arrow_scale=7.0)
    dir2d_path = out_dir / dir2d_name
    save_direction_sections_html(dir2d_fig, dir2d_path, ds, arrow_spacing_um=arrow_spacing, arrow_scale=7.0)
    print(f'    saved {dir2d_path} ({dir2d_path.stat().st_size / (1024**2):.1f} MB)')
    del dir2d_fig
    gc.collect()
    sections_name = '10_Orthogonal_Sections_2D.html'
    print(f'  building {sections_name} ...')
    sections_fig = make_orthogonal_sections_figure(ds, metric=settings.get('warped_metric', 'displacement'))
    sections_path = out_dir / sections_name
    save_orthogonal_sections_html(sections_fig, sections_path, ds, settings.get('warped_metric', 'displacement'))
    print(f'    saved {sections_path} ({sections_path.stat().st_size / (1024**2):.1f} MB)')
    del sections_fig
    gc.collect()
    warped_name = '11_Warped_Grid_2D.html'
    print(f'  building {warped_name} ...')
    warped_fig = make_orthogonal_warped_grid_figure(ds, metric=settings.get('warped_metric', 'displacement'), context=settings.get('warped_context', 'Baseline mask'), grid_spacing_um=settings.get('warped_grid_spacing_um', 25.0), warp_scale=settings.get('warped_warp_scale', 3.0))
    warped_path = out_dir / warped_name
    save_orthogonal_warped_grid_html(warped_fig, warped_path, ds, metric=settings.get('warped_metric', 'displacement'), context=settings.get('warped_context', 'Baseline mask'), grid_spacing_um=settings.get('warped_grid_spacing_um', 25.0), warp_scale=settings.get('warped_warp_scale', 3.0), slab_um=settings.get('warped_slab_um', 0.0))
    print(f'    saved {warped_path} ({warped_path.stat().st_size / (1024**2):.1f} MB)')
    del warped_fig
    gc.collect()
    lattice_name = '12_Warped_Lattice_3D.html'
    print(f'  building {lattice_name} ...')
    lattice_fig = make_warped_lattice_3d_figure(ds, grid_spacing_um=settings.get('lattice_grid_spacing_um', 60.0), warp_scale=settings.get('lattice_warp_scale', 3.0), metric=settings.get('lattice_metric', 'displacement'), context=settings.get('lattice_context', 'Baseline vessels'), camera=camera)
    lattice_path = out_dir / lattice_name
    save_html(lattice_fig, lattice_path, lattice_path.stem, sync_scenes=False)
    print(f'    saved {lattice_path} ({lattice_path.stat().st_size / (1024**2):.1f} MB)')
    del lattice_fig
    gc.collect()
    (out_dir / '00_VIEWER_README.txt').write_text(
        f"INTERACTIVE DISTANCE-MAPPING 3D VIEWER V{VERSION}\n\nNEW IN V5.9.1\n- 11_Warped_Grid_2D.html now has Flip X / Flip Y / Flip Z controls.\n- 09_Displacement_Direction_Sections_2D.html also has flip controls.\n- 03_Displacement_Direction_3D.html uses clearer 3D line arrows instead of cones.\n",
        encoding='utf-8'
    )
    print('\nDone.')
    print('Open the HTML files in Chrome or Edge.')
    print('New: warped-grid flip controls and clearer 3D line arrows in the direction figure.')
    if first is not None:
        try:
            webbrowser.open(first.resolve().as_uri())
        except Exception:
            pass


if __name__ == '__main__':
    main()
