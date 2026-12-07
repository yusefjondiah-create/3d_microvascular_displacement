#!/usr/bin/env python3
"""Parameter sweep and ground-truth validation for distance-field registration.

This script orchestrates:
  1. distance_field_vessel_registration.py
  2. compare_distance_registration_to_ground_truth.py

Run without arguments to select datasets and GT files using file dialogs.  For
repeatable work, use a CSV manifest or a dataset root.  Every configuration is
kept in its own folder and can be resumed safely.

Example
-------
    python distance_registration_GT_parameter_sweep.py

    python distance_registration_GT_parameter_sweep.py \
        --dataset-root synthetic_subjects --output-dir sweep_results \
        --profile quick --spacing-zyx 1.0 0.3463 0.3463

Manifest columns
----------------
Required:
  dataset_id, baseline, target, gt_displacement, gt_magnitude, gt_jacobian
Optional per-dataset spacing:
  spacing_z_um, spacing_y_um, spacing_x_um

The final ranking deliberately balances accuracy in moving tissue against
false motion in stationary tissue.  It is a screening score, not a replacement
for examining the individual metrics and QC images.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import tifffile
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install numpy, matplotlib, and tifffile, plus the "
        "dependencies required by the registration and comparison scripts.\n"
        f"Original error: {exc}"
    ) from exc


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REGISTRATION_SCRIPT = SCRIPT_DIR / "distance_field_vessel_registration.py"
DEFAULT_COMPARISON_SCRIPT = SCRIPT_DIR / "compare_distance_registration_to_ground_truth.py"

REQUIRED_REGISTRATION_FILES = (
    "summary.json",
    "displacement_dx_um.tif",
    "displacement_dy_um.tif",
    "displacement_dz_um.tif",
    "displacement_magnitude_um.tif",
    "jacobian_determinant.tif",
    "vessel_support_mask.tif",
)
REQUIRED_COMPARISON_FILES = (
    "validation_metrics.csv",
    "validation_summary.json",
    "GT_displacement_magnitude_on_registration_grid.tif",
    "GT_jacobian_on_registration_grid.tif",
    "vector_endpoint_error_um.tif",
    "angular_error_degrees.tif",
)

SCORE_WEIGHTS = {
    "stationary_false_motion_p95_um": 0.25,
    "moving_magnitude_rmse_um": 0.20,
    "moving_endpoint_rmse_um": 0.20,
    "dz_rmse_um": 0.15,
    "jacobian_rmse": 0.10,
    "moving_angular_median_deg": 0.05,
    "nonpositive_jacobian_fraction": 0.05,
}


@dataclass(frozen=True)
class Dataset:
    dataset_id: str
    baseline: Path
    target: Path
    gt_displacement: Path
    gt_magnitude: Path
    gt_jacobian: Path
    spacing_zyx: tuple[float, float, float]


@dataclass(frozen=True)
class Config:
    registration_spacing_um: float
    distance_clip_um: float
    demons_smoothing: float
    max_update_step_um: float
    rigid_enabled: bool
    demons_iterations: tuple[int, ...]
    support_radius_um: float

    @property
    def config_id(self) -> str:
        iterations = "x".join(str(v) for v in self.demons_iterations)
        raw = (
            f"grid{self.registration_spacing_um:g}_clip{self.distance_clip_um:g}_"
            f"smooth{self.demons_smoothing:g}_step{self.max_update_step_um:g}_"
            f"rigid{int(self.rigid_enabled)}_it{iterations}_support{self.support_radius_um:g}"
        )
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:6]
        return f"{slug}_{digest}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Sweep distance-registration parameters, validate each run against displacement, "
            "magnitude, and Jacobian NIfTI ground truth, and rank the configurations."
        )
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument("--dataset-manifest", type=Path, help="CSV dataset manifest")
    source.add_argument(
        "--dataset-root",
        type=Path,
        help="Root containing one folder per dataset, or one dataset directly",
    )
    p.add_argument("--output-dir", type=Path, help="Sweep output folder")
    p.add_argument(
        "--profile",
        choices=("quick", "standard", "full"),
        default="full",
        help="Curated sweep size: quick=12, standard=36, full=72 configurations",
    )
    p.add_argument(
        "--parameter-grid-json",
        type=Path,
        help="Custom JSON list of configuration objects; overrides --profile",
    )
    p.add_argument(
        "--spacing-zyx",
        nargs=3,
        type=float,
        default=(1.0, 1.0, 1.0),
        metavar=("Z", "Y", "X"),
        help="Default input voxel spacing in micrometres",
    )
    p.add_argument("--support-radius-um", type=float, default=10.0)
    p.add_argument("--stationary-threshold-um", type=float, default=0.1)
    p.add_argument("--moving-threshold-um", type=float, default=0.5)
    p.add_argument("--strong-motion-threshold-um", type=float, default=3.0)
    p.add_argument("--angular-motion-threshold-um", type=float, default=0.5)
    p.add_argument(
        "--gt-convention",
        choices=("prior_gt", "identity"),
        default="prior_gt",
        help="GT coordinate convention passed to the comparison script",
    )
    p.add_argument("--registration-script", type=Path, default=DEFAULT_REGISTRATION_SCRIPT)
    p.add_argument("--comparison-script", type=Path, default=DEFAULT_COMPARISON_SCRIPT)
    p.add_argument("--python", default=sys.executable, help="Python executable for child scripts")
    p.add_argument("--max-configs", type=int, help="Only run the first N configurations")
    p.add_argument("--force", action="store_true", help="Rerun completed configurations")
    p.add_argument("--dry-run", action="store_true", help="Prepare manifests without registration")
    p.add_argument(
        "--continue-on-error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Continue the sweep if a single configuration fails",
    )
    return p.parse_args()


def natural_key(value: str) -> list[object]:
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", value)]


def safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("_.")
    return cleaned or "dataset"


def absolute_from(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def validate_dataset(dataset: Dataset) -> None:
    paths = {
        "baseline": dataset.baseline,
        "target": dataset.target,
        "GT displacement": dataset.gt_displacement,
        "GT magnitude": dataset.gt_magnitude,
        "GT Jacobian": dataset.gt_jacobian,
    }
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Dataset '{dataset.dataset_id}' has missing inputs:\n  " + "\n  ".join(missing)
        )
    if any(value <= 0 for value in dataset.spacing_zyx):
        raise ValueError(f"Dataset '{dataset.dataset_id}' has non-positive voxel spacing")


def unique_dataset_ids(datasets: Sequence[Dataset]) -> list[Dataset]:
    counts: dict[str, int] = defaultdict(int)
    result = []
    for item in datasets:
        base = safe_id(item.dataset_id)
        counts[base] += 1
        dataset_id = base if counts[base] == 1 else f"{base}_{counts[base]}"
        result.append(
            Dataset(
                dataset_id,
                item.baseline,
                item.target,
                item.gt_displacement,
                item.gt_magnitude,
                item.gt_jacobian,
                item.spacing_zyx,
            )
        )
    return result


def load_manifest(path: Path, default_spacing: Sequence[float]) -> list[Dataset]:
    path = path.resolve()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {
        "dataset_id",
        "baseline",
        "target",
        "gt_displacement",
        "gt_magnitude",
        "gt_jacobian",
    }
    if not rows:
        raise ValueError(f"Manifest contains no datasets: {path}")
    missing_columns = required - set(rows[0])
    if missing_columns:
        raise ValueError(f"Manifest is missing columns: {sorted(missing_columns)}")
    datasets = []
    for row in rows:
        spacing = tuple(
            float(row.get(column) or default)
            for column, default in zip(
                ("spacing_z_um", "spacing_y_um", "spacing_x_um"), default_spacing
            )
        )
        datasets.append(
            Dataset(
                safe_id(row["dataset_id"]),
                absolute_from(row["baseline"], path.parent),
                absolute_from(row["target"], path.parent),
                absolute_from(row["gt_displacement"], path.parent),
                absolute_from(row["gt_magnitude"], path.parent),
                absolute_from(row["gt_jacobian"], path.parent),
                spacing,
            )
        )
    return unique_dataset_ids(datasets)


def find_by_patterns(folder: Path, patterns: Sequence[str]) -> Path | None:
    files = [path for path in folder.rglob("*") if path.is_file()]
    for pattern in patterns:
        regex = re.compile(pattern, re.IGNORECASE)
        candidates = sorted((p for p in files if regex.search(p.name)), key=lambda p: natural_key(str(p)))
        if candidates:
            return candidates[0]
    return None


def discover_one_dataset(folder: Path, default_spacing: Sequence[float]) -> Dataset | None:
    baseline = find_by_patterns(
        folder,
        (
            r"^original_image\.tiff?$",
            r"^baseline.*\.tiff?$",
            r"(?:^|_)d1(?:_|\.).*\.tiff?$",
            r"day[_ -]?1.*\.tiff?$",
        ),
    )
    target = find_by_patterns(
        folder,
        (
            r"^deformed_image\.tiff?$",
            r"^target.*\.tiff?$",
            r"(?:^|_)d2(?:_|\.).*\.tiff?$",
            r"day[_ -]?2.*\.tiff?$",
        ),
    )
    gt_displacement = find_by_patterns(
        folder,
        (
            r"^displacement_ground_truth\.nii(?:\.gz)?$",
            r"gt.*(?:displacement|disp|vector).*\.nii(?:\.gz)?$",
        ),
    )
    gt_magnitude = find_by_patterns(
        folder,
        (
            r"^displacement_magnitude_ground_truth\.nii(?:\.gz)?$",
            r"gt.*magnitude.*\.nii(?:\.gz)?$",
        ),
    )
    gt_jacobian = find_by_patterns(
        folder,
        (
            r"^jacobian_determinant_ground_truth\.nii(?:\.gz)?$",
            r"gt.*jacobian.*\.nii(?:\.gz)?$",
        ),
    )
    values = (baseline, target, gt_displacement, gt_magnitude, gt_jacobian)
    if any(value is None for value in values):
        return None
    return Dataset(
        safe_id(folder.name),
        baseline.resolve(),  # type: ignore[union-attr]
        target.resolve(),  # type: ignore[union-attr]
        gt_displacement.resolve(),  # type: ignore[union-attr]
        gt_magnitude.resolve(),  # type: ignore[union-attr]
        gt_jacobian.resolve(),  # type: ignore[union-attr]
        tuple(float(v) for v in default_spacing),
    )


def discover_datasets(root: Path, default_spacing: Sequence[float]) -> list[Dataset]:
    root = root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    datasets = []
    # Try one dataset per immediate child first. Because discovery inside a
    # dataset is recursive, testing the root first could accidentally combine
    # files from different subject folders.
    for folder in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name)):
        dataset = discover_one_dataset(folder, default_spacing)
        if dataset is not None:
            datasets.append(dataset)
    if not datasets:
        direct = discover_one_dataset(root, default_spacing)
        if direct is not None:
            datasets.append(direct)
    if not datasets:
        raise FileNotFoundError(
            f"No complete datasets were auto-discovered below {root}. "
            "Use --dataset-manifest or run without arguments for file pickers."
        )
    return unique_dataset_ids(datasets)


def collect_with_gui(default_spacing: Sequence[float]) -> tuple[list[Dataset], Path]:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog
    except ImportError as exc:
        raise SystemExit(
            "Tkinter is unavailable. Supply --dataset-manifest/--dataset-root and --output-dir."
        ) from exc

    root = tk.Tk()
    root.withdraw()
    output = filedialog.askdirectory(title="Choose output folder for the parameter sweep")
    if not output:
        raise SystemExit("No output folder selected")

    datasets: list[Dataset] = []
    while True:
        default_name = f"subject_{len(datasets) + 1:02d}"
        name = simpledialog.askstring(
            "Dataset name",
            "Name for this dummy-deformation subject:",
            initialvalue=default_name,
            parent=root,
        )
        if name is None:
            if datasets:
                break
            raise SystemExit("No dataset selected")

        def choose(title: str, types: list[tuple[str, str]]) -> Path:
            value = filedialog.askopenfilename(title=title, filetypes=types, parent=root)
            if not value:
                raise SystemExit(f"Selection cancelled: {title}")
            return Path(value).resolve()

        baseline = choose(
            f"{name}: choose BASELINE binary TIFF",
            [("TIFF", "*.tif *.tiff"), ("All files", "*.*")],
        )
        target = choose(
            f"{name}: choose DEFORMED/TARGET binary TIFF",
            [("TIFF", "*.tif *.tiff"), ("All files", "*.*")],
        )
        gt_displacement = choose(
            f"{name}: choose GT DISPLACEMENT NIfTI",
            [("NIfTI", "*.nii *.nii.gz"), ("All files", "*.*")],
        )
        gt_magnitude = choose(
            f"{name}: choose GT MAGNITUDE NIfTI",
            [("NIfTI", "*.nii *.nii.gz"), ("All files", "*.*")],
        )
        gt_jacobian = choose(
            f"{name}: choose GT JACOBIAN NIfTI",
            [("NIfTI", "*.nii *.nii.gz"), ("All files", "*.*")],
        )
        datasets.append(
            Dataset(
                safe_id(name),
                baseline,
                target,
                gt_displacement,
                gt_magnitude,
                gt_jacobian,
                tuple(float(v) for v in default_spacing),
            )
        )
        if not messagebox.askyesno("Add dataset", "Add another dummy-deformation subject?", parent=root):
            break
    root.destroy()
    return unique_dataset_ids(datasets), Path(output).resolve()


def make_config(
    grid: float,
    clip: float,
    smoothing: float,
    step: float,
    rigid: bool,
    iterations: Sequence[int],
    support: float,
) -> Config:
    return Config(
        float(grid),
        float(clip),
        float(smoothing),
        float(step),
        bool(rigid),
        tuple(int(v) for v in iterations),
        float(support),
    )


def profile_configs(profile: str, support: float) -> list[Config]:
    if profile == "quick":
        values = [
            (4, 20, 1.5, 2, True, (60, 100)),
            (4, 20, 1.5, 2, False, (60, 100)),
            (4, 10, 1.0, 1, True, (80, 150)),
            (4, 10, 1.0, 1, False, (80, 150)),
            (4, 15, 1.0, 1, True, (80, 150)),
            (4, 15, 1.0, 1, False, (80, 150)),
            (2, 10, 1.0, 1, True, (80, 150)),
            (2, 10, 1.0, 1, False, (80, 150)),
            (2, 15, 1.0, 1, True, (80, 150)),
            (2, 15, 1.0, 1, False, (80, 150)),
            (2, 20, 1.5, 2, True, (60, 100)),
            (2, 20, 1.5, 2, False, (60, 100)),
        ]
        return [make_config(*value, support) for value in values]

    configs = []
    steps = (1.0,) if profile == "standard" else (1.0, 2.0)
    for grid in (4.0, 2.0):
        for clip in (10.0, 15.0, 20.0):
            for smoothing in (0.75, 1.0, 1.5):
                for step in steps:
                    for rigid in (False, True):
                        configs.append(make_config(grid, clip, smoothing, step, rigid, (80, 150), support))
    return configs


def custom_configs(path: Path, default_support: float) -> list[Config]:
    with path.resolve().open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if isinstance(payload, dict):
        payload = payload.get("configurations")
    if not isinstance(payload, list) or not payload:
        raise ValueError("Custom parameter JSON must contain a non-empty list")
    result = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("Each custom configuration must be a JSON object")
        result.append(
            make_config(
                item["registration_spacing_um"],
                item["distance_clip_um"],
                item["demons_smoothing"],
                item["max_update_step_um"],
                item.get("rigid_enabled", True),
                item.get("demons_iterations", (80, 150)),
                item.get("support_radius_um", default_support),
            )
        )
    return result


def write_csv(path: Path, rows: Sequence[dict], preferred: Sequence[str] = ()) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(preferred)
    seen = set(keys)
    for row in rows:
        for key in row:
            if key not in seen:
                keys.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_inputs(output_dir: Path, datasets: Sequence[Dataset], configs: Sequence[Config]) -> None:
    manifest_rows = []
    for dataset in datasets:
        manifest_rows.append(
            {
                "dataset_id": dataset.dataset_id,
                "baseline": str(dataset.baseline),
                "target": str(dataset.target),
                "gt_displacement": str(dataset.gt_displacement),
                "gt_magnitude": str(dataset.gt_magnitude),
                "gt_jacobian": str(dataset.gt_jacobian),
                "spacing_z_um": dataset.spacing_zyx[0],
                "spacing_y_um": dataset.spacing_zyx[1],
                "spacing_x_um": dataset.spacing_zyx[2],
            }
        )
    write_csv(output_dir / "dataset_manifest.csv", manifest_rows)
    config_rows = [{"config_id": item.config_id, **asdict(item)} for item in configs]
    for row in config_rows:
        row["demons_iterations"] = " ".join(str(v) for v in row["demons_iterations"])
    write_csv(output_dir / "parameter_grid.csv", config_rows)
    with (output_dir / "parameter_grid.json").open("w", encoding="utf-8") as stream:
        json.dump(
            [{"config_id": item.config_id, **asdict(item)} for item in configs],
            stream,
            indent=2,
        )


def folder_complete(folder: Path, required: Sequence[str]) -> bool:
    return folder.is_dir() and all((folder / name).is_file() for name in required)


def run_logged(command: Sequence[str], log_path: Path) -> float:
    start = time.perf_counter()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND\n" + " ".join(command) + "\n\nOUTPUT\n")
        log.flush()
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, text=True)
    elapsed = time.perf_counter() - start
    if process.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {process.returncode}; see {log_path}")
    return elapsed


def registration_command(
    args: argparse.Namespace,
    dataset: Dataset,
    config: Config,
    output: Path,
) -> list[str]:
    command = [
        args.python,
        str(args.registration_script.resolve()),
        str(dataset.baseline),
        str(dataset.target),
        "--output-dir",
        str(output),
        "--spacing-zyx",
        *(f"{v:g}" for v in dataset.spacing_zyx),
        "--mode",
        "deformable",
        "--registration-spacing-um",
        f"{config.registration_spacing_um:g}",
        "--distance-clip-um",
        f"{config.distance_clip_um:g}",
        "--support-radius-um",
        f"{config.support_radius_um:g}",
        "--demons-iterations",
        *(str(v) for v in config.demons_iterations),
        "--demons-smoothing",
        f"{config.demons_smoothing:g}",
        "--max-update-step-um",
        f"{config.max_update_step_um:g}",
    ]
    if not config.rigid_enabled:
        command.append("--no-rigid")
    if args.force:
        command.append("--overwrite")
    return command


def comparison_command(
    args: argparse.Namespace,
    dataset: Dataset,
    registration: Path,
    output: Path,
) -> list[str]:
    command = [
        args.python,
        str(args.comparison_script.resolve()),
        str(registration),
        str(dataset.gt_displacement),
        str(dataset.gt_magnitude),
        str(dataset.gt_jacobian),
        "--output-dir",
        str(output),
        "--convention",
        args.gt_convention,
        "--angular-motion-threshold-um",
        f"{args.angular_motion_threshold_um:g}",
    ]
    if args.force:
        command.append("--overwrite")
    return command


def numeric(value: object, default: float = float("nan")) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def percentile(values: np.ndarray, q: float) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.percentile(values, q)) if values.size else float("nan")


def rmse(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values**2))) if values.size else float("nan")


def lin_ccc(gt: np.ndarray, estimate: np.ndarray) -> float:
    valid = np.isfinite(gt) & np.isfinite(estimate)
    gt = np.asarray(gt[valid], dtype=np.float64)
    estimate = np.asarray(estimate[valid], dtype=np.float64)
    if gt.size < 3:
        return float("nan")
    mean_gt, mean_est = np.mean(gt), np.mean(estimate)
    covariance = np.mean((gt - mean_gt) * (estimate - mean_est))
    denominator = np.var(gt) + np.var(estimate) + (mean_gt - mean_est) ** 2
    return float(2 * covariance / denominator) if denominator > 1e-12 else float("nan")


def read_supported_metric_rows(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    return {row["metric"]: row for row in rows if row.get("region") == "supported"}


def collect_run_metrics(
    dataset: Dataset,
    config: Config,
    registration: Path,
    comparison: Path,
    args: argparse.Namespace,
    runtime_seconds: float,
) -> dict:
    support = tifffile.imread(registration / "vessel_support_mask.tif").astype(bool)
    estimated_magnitude = tifffile.imread(registration / "displacement_magnitude_um.tif").astype(float)
    estimated_jacobian = tifffile.imread(registration / "jacobian_determinant.tif").astype(float)
    gt_magnitude = tifffile.imread(
        comparison / "GT_displacement_magnitude_on_registration_grid.tif"
    ).astype(float)
    gt_jacobian = tifffile.imread(comparison / "GT_jacobian_on_registration_grid.tif").astype(float)
    endpoint = tifffile.imread(comparison / "vector_endpoint_error_um.tif").astype(float)
    angle = tifffile.imread(comparison / "angular_error_degrees.tif").astype(float)
    shapes = {
        value.shape
        for value in (support, estimated_magnitude, estimated_jacobian, gt_magnitude, gt_jacobian, endpoint, angle)
    }
    if len(shapes) != 1:
        raise ValueError(f"Metric TIFF shapes do not agree: {sorted(shapes)}")

    valid = (
        support
        & np.isfinite(estimated_magnitude)
        & np.isfinite(estimated_jacobian)
        & np.isfinite(gt_magnitude)
        & np.isfinite(gt_jacobian)
        & np.isfinite(endpoint)
    )
    stationary = valid & (gt_magnitude < args.stationary_threshold_um)
    moving = valid & (gt_magnitude >= args.moving_threshold_um)
    strong = valid & (gt_magnitude >= args.strong_motion_threshold_um)
    angular = moving & np.isfinite(angle)
    magnitude_error = estimated_magnitude - gt_magnitude
    jacobian_error = estimated_jacobian - gt_jacobian

    validation = read_supported_metric_rows(comparison / "validation_metrics.csv")
    with (registration / "summary.json").open(encoding="utf-8") as stream:
        registration_summary = json.load(stream)
    with (comparison / "validation_summary.json").open(encoding="utf-8") as stream:
        validation_summary = json.load(stream)

    row = {
        "dataset_id": dataset.dataset_id,
        "config_id": config.config_id,
        **asdict(config),
        "demons_iterations": " ".join(str(v) for v in config.demons_iterations),
        "status": "success",
        "runtime_seconds": runtime_seconds,
        "coordinate_warning": validation_summary.get("coordinate_warning") or "",
        "supported_voxels": int(np.sum(valid)),
        "stationary_voxels": int(np.sum(stationary)),
        "moving_voxels": int(np.sum(moving)),
        "strong_motion_voxels": int(np.sum(strong)),
        "dice_before": numeric(registration_summary.get("dice_before")),
        "dice_after": numeric(registration_summary.get("dice_after")),
        "stationary_false_motion_median_um": percentile(estimated_magnitude[stationary], 50),
        "stationary_false_motion_p95_um": percentile(estimated_magnitude[stationary], 95),
        "moving_magnitude_rmse_um": rmse(magnitude_error[moving]),
        "moving_magnitude_bias_um": (
            float(np.mean(magnitude_error[moving])) if np.any(moving) else float("nan")
        ),
        "moving_magnitude_ccc": lin_ccc(gt_magnitude[moving], estimated_magnitude[moving]),
        "strong_magnitude_rmse_um": rmse(magnitude_error[strong]),
        "strong_magnitude_bias_um": (
            float(np.mean(magnitude_error[strong])) if np.any(strong) else float("nan")
        ),
        "moving_endpoint_rmse_um": rmse(endpoint[moving]),
        "moving_endpoint_median_um": percentile(endpoint[moving], 50),
        "moving_endpoint_p95_um": percentile(endpoint[moving], 95),
        "moving_angular_median_deg": percentile(angle[angular], 50),
        "moving_angular_p95_deg": percentile(angle[angular], 95),
        "moving_jacobian_rmse": rmse(jacobian_error[moving]),
        "nonpositive_jacobian_fraction": (
            float(np.mean(estimated_jacobian[valid] <= 0)) if np.any(valid) else float("nan")
        ),
    }
    for name in ("dx", "dy", "dz", "magnitude", "jacobian"):
        metric = validation.get(name, {})
        row[f"{name}_rmse_um" if name != "jacobian" else "jacobian_rmse"] = numeric(metric.get("rmse"))
        row[f"{name}_ccc"] = numeric(metric.get("lin_ccc"))
        row[f"{name}_bias"] = numeric(metric.get("bias_estimate_minus_gt"))
    return row


def average_ranks(rows: Sequence[dict], metric: str) -> dict[str, float]:
    finite = [(index, numeric(row.get(metric))) for index, row in enumerate(rows)]
    finite = [(index, value) for index, value in finite if math.isfinite(value)]
    result = {row["config_id"]: 1.0 for row in rows}
    if not finite:
        return result
    finite.sort(key=lambda pair: pair[1])
    n = len(finite)
    position = 0
    while position < n:
        end = position + 1
        while end < n and math.isclose(finite[end][1], finite[position][1], rel_tol=1e-12, abs_tol=1e-12):
            end += 1
        average_position = (position + end - 1) / 2
        normalized = average_position / max(n - 1, 1)
        for index, _ in finite[position:end]:
            result[rows[index]["config_id"]] = normalized
        position = end
    return result


def score_rows(rows: list[dict]) -> None:
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("status") == "success":
            by_dataset[str(row["dataset_id"])].append(row)
    for dataset_rows in by_dataset.values():
        rank_maps = {metric: average_ranks(dataset_rows, metric) for metric in SCORE_WEIGHTS}
        for row in dataset_rows:
            contributions = []
            available_weight = 0.0
            for metric, weight in SCORE_WEIGHTS.items():
                value = numeric(row.get(metric))
                if math.isfinite(value):
                    contributions.append(weight * rank_maps[metric][row["config_id"]])
                    available_weight += weight
            row["composite_score"] = (
                float(sum(contributions) / available_weight) if available_weight else float("nan")
            )


def group_values(rows: Sequence[dict], key: str) -> list[float]:
    return [numeric(row.get(key)) for row in rows if math.isfinite(numeric(row.get(key)))]


def aggregate_rankings(rows: Sequence[dict], configs: Sequence[Config], dataset_count: int) -> list[dict]:
    by_config: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("status") == "success":
            by_config[str(row["config_id"])].append(row)
    ranking = []
    for config in configs:
        config_rows = by_config.get(config.config_id, [])
        scores = group_values(config_rows, "composite_score")
        success_fraction = len(config_rows) / max(dataset_count, 1)
        mean_score = float(np.mean(scores)) if scores else float("nan")
        result = {
            "config_id": config.config_id,
            **asdict(config),
            "demons_iterations": " ".join(str(v) for v in config.demons_iterations),
            "successful_datasets": len(config_rows),
            "dataset_count": dataset_count,
            "success_fraction": success_fraction,
            "mean_composite_score": mean_score,
            "median_composite_score": float(np.median(scores)) if scores else float("nan"),
            "worst_composite_score": float(np.max(scores)) if scores else float("nan"),
            "final_score": mean_score + (1.0 - success_fraction) if scores else float("inf"),
        }
        for metric in SCORE_WEIGHTS:
            values = group_values(config_rows, metric)
            result[f"mean_{metric}"] = float(np.mean(values)) if values else float("nan")
        for metric in ("dice_before", "dice_after", "moving_magnitude_ccc", "runtime_seconds"):
            values = group_values(config_rows, metric)
            result[f"mean_{metric}"] = float(np.mean(values)) if values else float("nan")
        ranking.append(result)
    ranking.sort(key=lambda row: numeric(row["final_score"], float("inf")))
    for index, row in enumerate(ranking, 1):
        row["rank"] = index
    return ranking


def parameter_effects(rows: Sequence[dict]) -> list[dict]:
    parameters = (
        "registration_spacing_um",
        "distance_clip_um",
        "demons_smoothing",
        "max_update_step_um",
        "rigid_enabled",
    )
    metrics = ("composite_score", *SCORE_WEIGHTS.keys())
    result = []
    successes = [row for row in rows if row.get("status") == "success"]
    for parameter in parameters:
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in successes:
            groups[str(row.get(parameter))].append(row)
        for value, group in sorted(groups.items(), key=lambda pair: natural_key(pair[0])):
            record = {"parameter": parameter, "value": value, "runs": len(group)}
            for metric in metrics:
                values = group_values(group, metric)
                record[f"median_{metric}"] = float(np.median(values)) if values else float("nan")
                record[f"mean_{metric}"] = float(np.mean(values)) if values else float("nan")
            result.append(record)
    return result


def plotting_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "font.size": 9,
        }
    )


def save_figures(output_dir: Path, rows: Sequence[dict], ranking: Sequence[dict], effects: Sequence[dict]) -> list[Path]:
    plotting_style()
    figures: list[Path] = []
    finite_ranking = [row for row in ranking if math.isfinite(numeric(row.get("final_score")))]
    if not finite_ranking:
        return figures

    top = finite_ranking[: min(15, len(finite_ranking))]
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.38 * len(top))))
    labels = [f"#{row['rank']} {row['config_id']}" for row in reversed(top)]
    values = [numeric(row["final_score"]) for row in reversed(top)]
    colors = ["#159e93" if index == len(top) - 1 else "#4472c4" for index in range(len(top))]
    ax.barh(labels, values, color=colors)
    ax.set_xlabel("Final score (lower is better)")
    ax.set_title("Top registration configurations across datasets")
    fig.tight_layout()
    path = output_dir / "01_configuration_ranking.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)

    successful = [row for row in rows if row.get("status") == "success"]
    x = np.asarray([numeric(row.get("stationary_false_motion_p95_um")) for row in successful])
    y = np.asarray([numeric(row.get("moving_endpoint_rmse_um")) for row in successful])
    score = np.asarray([numeric(row.get("composite_score")) for row in successful])
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(score)
    if np.any(valid):
        fig, ax = plt.subplots(figsize=(8, 6))
        points = ax.scatter(x[valid], y[valid], c=score[valid], cmap="viridis_r", s=45, alpha=0.8)
        ax.set_xlabel("Stationary false motion, p95 (µm)")
        ax.set_ylabel("Moving-region endpoint RMSE (µm)")
        ax.set_title("Stationary-versus-moving accuracy tradeoff")
        fig.colorbar(points, ax=ax, label="Within-dataset composite score")
        fig.tight_layout()
        path = output_dir / "02_stationary_vs_moving_tradeoff.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        figures.append(path)

    parameters = [
        "registration_spacing_um",
        "distance_clip_um",
        "demons_smoothing",
        "max_update_step_um",
        "rigid_enabled",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    axes_flat = axes.ravel()
    for ax, parameter in zip(axes_flat, parameters):
        values = [row for row in effects if row["parameter"] == parameter]
        labels = [row["value"] for row in values]
        heights = [numeric(row.get("median_composite_score")) for row in values]
        ax.bar(labels, heights, color="#4472c4")
        ax.set_title(parameter.replace("_", " "))
        ax.set_ylabel("Median composite score")
    axes_flat[-1].axis("off")
    fig.suptitle("Marginal parameter effects (lower is better)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = output_dir / "03_parameter_effects.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    figures.append(path)

    dataset_ids = sorted({str(row["dataset_id"]) for row in successful}, key=natural_key)
    top_ids = [row["config_id"] for row in finite_ranking[: min(10, len(finite_ranking))]]
    if dataset_ids and top_ids:
        matrix = np.full((len(dataset_ids), len(top_ids)), np.nan)
        lookup = {(str(row["dataset_id"]), str(row["config_id"])): row for row in successful}
        for i, dataset_id in enumerate(dataset_ids):
            for j, config_id in enumerate(top_ids):
                matrix[i, j] = numeric(lookup.get((dataset_id, config_id), {}).get("composite_score"))
        fig, ax = plt.subplots(figsize=(max(8, 1.05 * len(top_ids)), max(3.5, 0.5 * len(dataset_ids))))
        image = ax.imshow(matrix, aspect="auto", cmap="viridis_r", vmin=0, vmax=1)
        ax.set_xticks(np.arange(len(top_ids)), [f"#{j + 1}" for j in range(len(top_ids))])
        ax.set_yticks(np.arange(len(dataset_ids)), dataset_ids)
        ax.set_xlabel("Overall configuration rank")
        ax.set_title("Top configurations by dataset")
        fig.colorbar(image, ax=ax, label="Within-dataset composite score")
        fig.tight_layout()
        path = output_dir / "04_top_configs_by_dataset.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        figures.append(path)
    return figures


def format_value(value: object, digits: int = 4) -> str:
    number = numeric(value)
    return f"{number:.{digits}g}" if math.isfinite(number) else "NA"


def write_report(
    output_dir: Path,
    datasets: Sequence[Dataset],
    configs: Sequence[Config],
    rows: Sequence[dict],
    ranking: Sequence[dict],
    failures: Sequence[dict],
    figures: Sequence[Path],
    args: argparse.Namespace,
) -> Path:
    best = next((row for row in ranking if math.isfinite(numeric(row.get("final_score")))), None)
    top_rows = [row for row in ranking if math.isfinite(numeric(row.get("final_score")))][:10]
    figure_html = "\n".join(
        f'<figure><img src="{html.escape(path.name)}" alt="{html.escape(path.stem)}"><figcaption>{html.escape(path.stem.replace("_", " "))}</figcaption></figure>'
        for path in figures
    )
    if best is None:
        best_html = "<p>No configuration completed successfully.</p>"
    else:
        best_html = f"""
        <div class="best">
          <h2>Best overall configuration</h2>
          <p><code>{html.escape(str(best['config_id']))}</code></p>
          <ul>
            <li>Registration spacing: {best['registration_spacing_um']} µm</li>
            <li>Distance clip: {best['distance_clip_um']} µm</li>
            <li>Demons smoothing: {best['demons_smoothing']} voxels</li>
            <li>Maximum update: {best['max_update_step_um']} µm</li>
            <li>Rigid initialization: {best['rigid_enabled']}</li>
            <li>Iterations: {html.escape(str(best['demons_iterations']))}</li>
            <li>Final score: {format_value(best['final_score'])}</li>
          </ul>
        </div>"""
    table_rows = "\n".join(
        "<tr>"
        f"<td>{row['rank']}</td><td><code>{html.escape(str(row['config_id']))}</code></td>"
        f"<td>{format_value(row['final_score'])}</td>"
        f"<td>{format_value(row.get('mean_stationary_false_motion_p95_um'))}</td>"
        f"<td>{format_value(row.get('mean_moving_endpoint_rmse_um'))}</td>"
        f"<td>{format_value(row.get('mean_dz_rmse_um'))}</td>"
        f"<td>{format_value(row.get('mean_jacobian_rmse'))}</td>"
        f"<td>{format_value(row.get('mean_dice_after'))}</td>"
        f"<td>{row['successful_datasets']}/{row['dataset_count']}</td>"
        "</tr>"
        for row in top_rows
    )
    weights = ", ".join(f"{key}={value:g}" for key, value in SCORE_WEIGHTS.items())
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Distance-registration parameter sweep</title>
<style>
body{{font-family:Arial,sans-serif;max-width:1280px;margin:32px auto;padding:0 20px;color:#17202a;line-height:1.45}}
h1,h2{{color:#17365d}} .best{{background:#eef8f6;border-left:5px solid #159e93;padding:12px 22px}}
table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{padding:7px;border:1px solid #ccd5df;text-align:right}}
th{{background:#17365d;color:white}} td:nth-child(2),th:nth-child(2){{text-align:left}} code{{font-size:11px}}
figure{{margin:28px 0}} img{{max-width:100%;height:auto;border:1px solid #d9dfe6}} figcaption{{color:#566573}}
.note{{background:#fff8e6;border-left:5px solid #e1a100;padding:10px 18px}} .small{{color:#566573;font-size:13px}}
</style></head><body>
<h1>Distance-registration parameter sweep</h1>
<p>Datasets: <strong>{len(datasets)}</strong>. Configurations: <strong>{len(configs)}</strong>.
Successful runs: <strong>{sum(row.get('status') == 'success' for row in rows)}</strong>.
Failed runs: <strong>{len(failures)}</strong>.</p>
{best_html}
<div class="note"><strong>Interpretation:</strong> lower scores are better. Ranking is computed within each dataset, then aggregated across datasets. It rewards low false motion in stationary tissue and accurate motion/Jacobian estimation in moving tissue. Always inspect the individual metrics and registration QC images before selecting a final method.</div>
<h2>Top configurations</h2>
<table><thead><tr><th>Rank</th><th>Configuration</th><th>Final score</th><th>Stationary p95 (µm)</th><th>Moving endpoint RMSE (µm)</th><th>DZ RMSE (µm)</th><th>Jacobian RMSE</th><th>Dice after</th><th>Datasets</th></tr></thead>
<tbody>{table_rows}</tbody></table>
<h2>Figures</h2>{figure_html}
<h2>Scoring and thresholds</h2>
<p class="small">Weights: {html.escape(weights)}.</p>
<p class="small">Stationary: GT magnitude &lt; {args.stationary_threshold_um:g} µm. Moving: GT magnitude ≥ {args.moving_threshold_um:g} µm. Strong motion: GT magnitude ≥ {args.strong_motion_threshold_um:g} µm. Angular analysis: moving threshold plus finite angle. Failure penalty: 1 − success fraction.</p>
<h2>Files</h2>
<ul><li><a href="config_ranking.csv">config_ranking.csv</a></li><li><a href="all_run_metrics.csv">all_run_metrics.csv</a></li><li><a href="parameter_effects.csv">parameter_effects.csv</a></li><li><a href="dataset_manifest.csv">dataset_manifest.csv</a></li><li><a href="failures.csv">failures.csv</a></li></ul>
</body></html>"""
    path = output_dir / "parameter_sweep_report.html"
    path.write_text(document, encoding="utf-8")
    return path


def main() -> int:
    args = parse_args()
    if args.support_radius_um <= 0:
        raise ValueError("--support-radius-um must be positive")
    thresholds = (
        args.stationary_threshold_um,
        args.moving_threshold_um,
        args.strong_motion_threshold_um,
        args.angular_motion_threshold_um,
    )
    if any(value < 0 for value in thresholds):
        raise ValueError("Motion thresholds cannot be negative")
    if args.stationary_threshold_um >= args.moving_threshold_um:
        raise ValueError("Stationary threshold must be lower than moving threshold")
    if not args.registration_script.is_file():
        raise FileNotFoundError(f"Registration script not found: {args.registration_script}")
    if not args.comparison_script.is_file():
        raise FileNotFoundError(f"Comparison script not found: {args.comparison_script}")

    if args.dataset_manifest:
        datasets = load_manifest(args.dataset_manifest, args.spacing_zyx)
        if args.output_dir is None:
            raise ValueError("--output-dir is required with --dataset-manifest")
        output_dir = args.output_dir.resolve()
    elif args.dataset_root:
        datasets = discover_datasets(args.dataset_root, args.spacing_zyx)
        if args.output_dir is None:
            raise ValueError("--output-dir is required with --dataset-root")
        output_dir = args.output_dir.resolve()
    else:
        datasets, gui_output = collect_with_gui(args.spacing_zyx)
        output_dir = args.output_dir.resolve() if args.output_dir else gui_output

    for dataset in datasets:
        validate_dataset(dataset)
    configs = (
        custom_configs(args.parameter_grid_json, args.support_radius_um)
        if args.parameter_grid_json
        else profile_configs(args.profile, args.support_radius_um)
    )
    if args.max_configs is not None:
        if args.max_configs <= 0:
            raise ValueError("--max-configs must be positive")
        configs = configs[: args.max_configs]
    output_dir.mkdir(parents=True, exist_ok=True)
    write_inputs(output_dir, datasets, configs)
    with (output_dir / "sweep_settings.json").open("w", encoding="utf-8") as stream:
        settings = vars(args).copy()
        settings.update({key: str(value) for key, value in settings.items() if isinstance(value, Path)})
        json.dump(settings, stream, indent=2)

    print(f"Datasets: {len(datasets)}")
    print(f"Configurations: {len(configs)}")
    print(f"Planned registration/comparison pairs: {len(datasets) * len(configs)}")
    print(f"Output: {output_dir}")
    if args.dry_run:
        print("Dry run complete. Manifests were written; no registrations were started.")
        return 0

    all_rows: list[dict] = []
    failures: list[dict] = []
    total = len(datasets) * len(configs)
    counter = 0
    for dataset in datasets:
        for config in configs:
            counter += 1
            run_root = output_dir / "runs" / dataset.dataset_id / config.config_id
            registration = run_root / "registration"
            comparison = run_root / "comparison"
            logs = run_root / "logs"
            print(f"[{counter}/{total}] {dataset.dataset_id} | {config.config_id}", flush=True)
            try:
                elapsed = 0.0
                executed = False
                if args.force or not folder_complete(registration, REQUIRED_REGISTRATION_FILES):
                    registration.mkdir(parents=True, exist_ok=True)
                    elapsed += run_logged(
                        registration_command(args, dataset, config, registration),
                        logs / "registration.log",
                    )
                    executed = True
                if args.force or not folder_complete(comparison, REQUIRED_COMPARISON_FILES):
                    comparison.mkdir(parents=True, exist_ok=True)
                    elapsed += run_logged(
                        comparison_command(args, dataset, registration, comparison),
                        logs / "comparison.log",
                    )
                    executed = True
                row = collect_run_metrics(
                    dataset,
                    config,
                    registration,
                    comparison,
                    args,
                    elapsed if executed else float("nan"),
                )
                all_rows.append(row)
            except Exception as exc:
                failure = {
                    "dataset_id": dataset.dataset_id,
                    "config_id": config.config_id,
                    "error": str(exc),
                    "run_folder": str(run_root),
                }
                failures.append(failure)
                all_rows.append(
                    {
                        "dataset_id": dataset.dataset_id,
                        "config_id": config.config_id,
                        **asdict(config),
                        "demons_iterations": " ".join(str(v) for v in config.demons_iterations),
                        "status": "failed",
                        "error": str(exc),
                    }
                )
                print(f"  FAILED: {exc}", file=sys.stderr, flush=True)
                if not args.continue_on_error:
                    raise
            write_csv(output_dir / "all_run_metrics.partial.csv", all_rows)
            write_csv(output_dir / "failures.csv", failures)

    score_rows(all_rows)
    ranking = aggregate_rankings(all_rows, configs, len(datasets))
    effects = parameter_effects(all_rows)
    write_csv(output_dir / "all_run_metrics.csv", all_rows)
    write_csv(output_dir / "config_ranking.csv", ranking, ("rank", "config_id", "final_score"))
    write_csv(output_dir / "parameter_effects.csv", effects)
    write_csv(output_dir / "failures.csv", failures)
    figures = save_figures(output_dir, all_rows, ranking, effects)
    report = write_report(output_dir, datasets, configs, all_rows, ranking, failures, figures, args)
    partial = output_dir / "all_run_metrics.partial.csv"
    if partial.exists():
        partial.unlink()

    best = next((row for row in ranking if math.isfinite(numeric(row.get("final_score")))), None)
    print("\nSweep finished.")
    if best:
        print(f"Best: #{best['rank']} {best['config_id']} (score={best['final_score']:.4g})")
    print(f"Report: {report}")
    print(f"Ranking: {output_dir / 'config_ranking.csv'}")
    if failures:
        print(f"Failures: {len(failures)}; see {output_dir / 'failures.csv'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Completed run folders and partial metrics were preserved.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
