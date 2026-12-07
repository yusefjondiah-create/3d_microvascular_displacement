#!/usr/bin/env python3
"""
Batch longitudinal vessel registration using distance transforms.

This controller runs ``distance_field_vessel_registration.py`` across a folder
of segmented 3-D TIFF stacks. It discovers subject, ROI, and imaging day from
file or folder names, builds two longitudinal comparison schemes, runs each
unique pair once, and compiles paper-oriented tables, figures, and an Excel
workbook.

Displacement convention
-----------------------
The pair-registration script separates motion into three components:

rigid correction:
    Global translation and rotation associated with mouse repositioning,
    microscope alignment, or stack location.

residual non-rigid displacement:
    Local deformation remaining after rigid correction. This is the primary
    biological measurement used in the existing displacement tables, figures,
    and standard displacement TIFF filenames.

combined displacement:
    Rigid plus non-rigid motion. This field produces the final registered mask
    and is exported only for audit purposes.

The batch report adds rigid-correction measurements and a separate rigid QC
figure while preserving the existing primary output names and structure.

Comparison schemes
------------------
baseline:
    D1 -> every later available day, such as D1->D2, D1->D3, D1->D4, D1->D7.

sequential:
    Each available day -> the next available day, such as D1->D2, D2->D3,
    D3->D4, D4->D7. "Previous day" therefore means the previous available
    imaging session, even when an intermediate day is absent.

The pair D1->D2 belongs to both schemes but is calculated only once.

Recommended folder or filename labels
--------------------------------------
Subject_05/ROI_2/D1_segmented.tif
Mouse05_ROI2_D3.tif
Animal-7/ROI-1/Day-4.tiff
window1_01753_14438_ROI1_d1_norm_iso0p9994_c0_QC_commonZ_Simple Segmentation_cleaned.tif

The default parser recognizes Subject, Subj, Mouse, Animal, Sample, ROI, Day,
and D labels. Use custom regular expressions when your naming differs.

First run
---------
Place this script beside ``distance_field_vessel_registration.py`` and run:

    python batch_distance_field_longitudinal_registration.py

The graphical selector asks for the image root and output folder.

Discovery-only run
------------------
    python batch_distance_field_longitudinal_registration.py INPUT_FOLDER \
        --discover-only

Inspect ``manifests/image_manifest.csv``. If automatic parsing fails, edit the
subject, roi, day, and include columns, then rerun with:

    python batch_distance_field_longitudinal_registration.py INPUT_FOLDER \
        --manifest-csv OUTPUT_FOLDER/manifests/image_manifest.csv

Recovering an interrupted or previously aggregated run
--------------------------------------------------------
Rerun the same command and keep the default ``--resume`` setting. Valid saved
pair folders are reused, not registered again. The controller rereads their
TIFF outputs one volume at a time, rebuilds the CSV/Excel tables, and recreates
the cross-subject figures. Use ``--no-resume`` only when the registrations
themselves must be recalculated.

Dependencies
------------
    python -m pip install numpy scipy matplotlib tifffile SimpleITK openpyxl
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import tifffile
    from openpyxl import Workbook, load_workbook
    from openpyxl.drawing.image import Image as ExcelImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install with:\n"
        "  python -m pip install numpy scipy matplotlib tifffile SimpleITK openpyxl\n"
        f"Original error: {exc}"
    ) from exc


DEFAULT_SUBJECT_REGEX = (
    r"(?i)(?:^|[^A-Za-z0-9])(?:subject|subj|mouse|animal|sample)[_\-\s]*([A-Za-z0-9]+)"
)
DEFAULT_ROI_REGEX = r"(?i)(?:^|[^A-Za-z0-9])roi[_\-\s]*([A-Za-z0-9]+)"
DEFAULT_DAY_REGEX = r"(?i)(?:^|[^A-Za-z0-9])(?:day|d)[_\-\s]*0*(\d+)"

OUTPUT_FILE_STEMS = {
    "registered_target_mask",
    "baseline_signed_distance_um",
    "target_signed_distance_um",
    "displacement_dx_um",
    "displacement_dy_um",
    "displacement_dz_um",
    "displacement_magnitude_um",
    "jacobian_determinant",
    "local_volume_change_percent",
    "log_jacobian",
    "vessel_support_mask",
    "rigid_registered_target_mask",
    "rigid_displacement_dx_um",
    "rigid_displacement_dy_um",
    "rigid_displacement_dz_um",
    "rigid_displacement_magnitude_um",
    "combined_displacement_dx_um",
    "combined_displacement_dy_um",
    "combined_displacement_dz_um",
    "combined_displacement_magnitude_um",
}


@dataclass
class ImageRecord:
    include: bool
    subject: str
    roi: str
    day: int | None
    file_path: Path
    relative_path: str
    parse_status: str
    notes: str = ""

    def as_dict(self) -> dict:
        return {
            "include": "yes" if self.include else "no",
            "subject": self.subject,
            "roi": self.roi,
            "day": self.day if self.day is not None else "",
            "file_path": str(self.file_path.resolve()),
            "relative_path": self.relative_path,
            "parse_status": self.parse_status,
            "notes": self.notes,
        }


@dataclass
class PairRecord:
    subject: str
    roi: str
    fixed_day: int
    target_day: int
    fixed_path: Path
    target_path: Path
    comparison_types: set[str] = field(default_factory=set)
    output_dir: Path | None = None

    @property
    def pair_key(self) -> tuple[str, str, int, int]:
        return self.subject, self.roi, self.fixed_day, self.target_day

    @property
    def pair_id(self) -> str:
        return f"{safe_name(self.subject)}__{safe_name(self.roi)}__D{self.fixed_day}_to_D{self.target_day}"

    def as_dict(self) -> dict:
        return {
            "pair_id": self.pair_id,
            "subject": self.subject,
            "roi": self.roi,
            "fixed_day": self.fixed_day,
            "target_day": self.target_day,
            "interval_days": self.target_day - self.fixed_day,
            "comparison_types": ";".join(sorted(self.comparison_types)),
            "is_baseline_comparison": "baseline" in self.comparison_types,
            "is_sequential_comparison": "sequential" in self.comparison_types,
            "fixed_path": str(self.fixed_path.resolve()),
            "target_path": str(self.target_path.resolve()),
            "output_dir": str(self.output_dir.resolve()) if self.output_dir else "",
        }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch D1-based and sequential distance-field registration of 3-D vessel masks."
    )
    p.add_argument("input_root", nargs="?", type=Path)
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument(
        "--registration-script",
        type=Path,
        default=Path(__file__).with_name("03_distance_field_vessel_registration.py"),
    )
    p.add_argument("--manifest-csv", type=Path, default=None)
    p.add_argument("--discover-only", action="store_true")
    p.add_argument(
        "--comparison-mode",
        choices=("both", "baseline", "sequential"),
        default="both",
    )
    p.add_argument("--baseline-day", type=int, default=1)
    p.add_argument("--subject-regex", default=DEFAULT_SUBJECT_REGEX)
    p.add_argument("--roi-regex", default=DEFAULT_ROI_REGEX)
    p.add_argument("--day-regex", default=DEFAULT_DAY_REGEX)
    p.add_argument(
        "--include-name-regex",
        default=r".*",
        help="Only TIFF paths matching this regex are considered. Example: (?i)segment|binary",
    )
    p.add_argument(
        "--exclude-name-regex",
        default=r"(?i)(registered|displacement|jacobian|distance|support|volume_change)",
    )
    p.add_argument(
        "--spacing-zyx",
        nargs=3,
        type=float,
        metavar=("Z", "Y", "X"),
        default=(1.0, 1.0, 1.0),
    )
    p.add_argument("--vessel-value", default="auto")
    p.add_argument(
        "--mode",
        choices=("rigid", "deformable"),
        default="deformable",
        help=(
            "Rigid only, or rigid followed by Demons. Deformable mode reports residual "
            "non-rigid displacement as the primary tissue-motion measurement."
        ),
    )
    p.add_argument("--registration-spacing-um", type=float, default=2.0)
    p.add_argument("--distance-clip-um", type=float, default=10.0)
    p.add_argument("--support-radius-um", type=float, default=10.0)
    p.add_argument("--demons-iterations", nargs="+", type=int, default=(80, 150))
    p.add_argument("--demons-smoothing", type=float, default=1)
    p.add_argument("--max-update-step-um", type=float, default=1.0)
    p.add_argument(
        "--no-rigid",
        action="store_true",
        help="Skip rigid correction. Intended only for controlled tests.",
    )
    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reuse pair folders containing a valid version-2 summary.json. Older combined-field "
            "outputs are rerun because they do not separate rigid and non-rigid motion."
        ),
    )
    p.add_argument(
    "--jacobian-smoothing-sigma-um",
    type=float,
    default=8,
    help="Physical Gaussian sigma for regional Jacobian maps in micrometres",
    )
    p.add_argument("--stop-on-error", action="store_true")
    p.add_argument("--qc-dice-after-min", type=float, default=0.65)
    p.add_argument("--qc-dice-improvement-min", type=float, default=0.0)
    p.add_argument("--qc-supported-fraction-min", type=float, default=0.10)
    p.add_argument("--qc-nonpositive-j-max", type=float, default=0.001)
    p.add_argument("--qc-p95-displacement-max-um", type=float, default=25.0)
    p.add_argument("--qc-vessel-volume-ratio-min", type=float, default=0.75)
    p.add_argument("--qc-vessel-volume-ratio-max", type=float, default=1.25)
    return p.parse_args()


def choose_root_with_gui(args: argparse.Namespace) -> argparse.Namespace:
    if args.input_root is not None:
        if args.output_root is None:
            args.output_root = args.input_root / "distance_registration_batch"
        return args
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise SystemExit("Supply input_root and --output-root on the command line.") from exc
    root = tk.Tk()
    root.withdraw()
    input_value = filedialog.askdirectory(title="Choose folder containing segmented vessel TIFFs")
    output_value = filedialog.askdirectory(title="Choose parent folder for batch results")
    root.destroy()
    if not input_value or not output_value:
        raise SystemExit("Folder selection was cancelled.")
    args.input_root = Path(input_value)
    args.output_root = Path(output_value) / "distance_registration_batch"
    return args


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    return cleaned.strip("._-") or "unknown"



def natural_key(value: str) -> list:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def first_match(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text)
    return match.group(1).strip() if match else None


def filename_prefix_identity(stem: str) -> tuple[str | None, str | None, str | None]:
    """Parse PREFIX_ROI#_d# names, using PREFIX as the subject/session key."""
    match = re.search(
        r"(?i)^(?P<subject>.+?)[_\-\s]+ROI[_\-\s]*(?P<roi>[A-Za-z0-9]+)"
        r".*?[_\-\s]+(?:day|d)[_\-\s]*0*(?P<day>\d+)(?:[_\-\s]|$)",
        stem,
    )
    if not match:
        return None, None, None
    return (
        match.group("subject").strip(" _-"),
        match.group("roi").strip(),
        match.group("day").strip(),
    )


def fallback_subject(relative: Path, roi: str | None, day: str | None) -> str | None:
    generic = {
        "images",
        "image",
        "segmentation",
        "segmentations",
        "segmented",
        "binary",
        "masks",
        "mask",
        "data",
        "dataset",
    }
    candidates = list(relative.parts[:-1])
    for part in reversed(candidates):
        lower = part.lower()
        if lower in generic:
            continue
        if re.search(r"(?i)(?:^|[^a-z0-9])roi[_\-\s]*[a-z0-9]+", part):
            continue
        if re.search(r"(?i)(?:^|[^a-z0-9])(?:day|d)[_\-\s]*\d+", part):
            continue
        if part == roi or part == day:
            continue
        return part
    return None


def discover_images(args: argparse.Namespace) -> list[ImageRecord]:
    root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    include_re = re.compile(args.include_name_regex)
    exclude_re = re.compile(args.exclude_name_regex)
    records = []
    candidates = sorted(
        [*root.rglob("*.tif"), *root.rglob("*.tiff")],
        key=lambda path: natural_key(str(path.relative_to(root))),
    )
    for path in candidates:
        resolved = path.resolve()
        if output_root == resolved or output_root in resolved.parents:
            continue
        if path.stem.lower() in OUTPUT_FILE_STEMS:
            continue
        relative = path.relative_to(root)
        text = " / ".join(relative.parts)
        if not include_re.search(text) or exclude_re.search(text):
            continue
        prefix_subject, prefix_roi, prefix_day = filename_prefix_identity(path.stem)
        subject = first_match(args.subject_regex, text) or prefix_subject
        roi = first_match(args.roi_regex, text) or prefix_roi
        day_text = first_match(args.day_regex, text) or prefix_day
        if subject is None:
            subject = fallback_subject(relative, roi, day_text)
        day = int(day_text) if day_text is not None and day_text.isdigit() else None
        missing = []
        if not subject:
            missing.append("subject")
        if not roi:
            missing.append("roi")
        if day is None:
            missing.append("day")
        status = "parsed" if not missing else "needs_edit"
        records.append(
            ImageRecord(
                include=True,
                subject=subject or "",
                roi=roi or "",
                day=day,
                file_path=resolved,
                relative_path=str(relative),
                parse_status=status,
                notes=("Missing: " + ", ".join(missing)) if missing else "",
            )
        )
    return records


def parse_bool(value: object) -> bool:
    return str(value).strip().lower() not in {"0", "false", "no", "n", "exclude", ""}


def load_manifest(path: Path, root: Path) -> list[ImageRecord]:
    records = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"include", "subject", "roi", "day", "file_path"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest lacks columns: {sorted(missing)}")
        for row in reader:
            raw_path = Path(row["file_path"])
            file_path = raw_path if raw_path.is_absolute() else root / raw_path
            day_text = str(row["day"]).strip()
            day = int(float(day_text)) if day_text else None
            subject = str(row["subject"]).strip()
            roi = str(row["roi"]).strip()
            missing_fields = [
                name
                for name, value in (("subject", subject), ("roi", roi), ("day", day))
                if value in (None, "")
            ]
            records.append(
                ImageRecord(
                    include=parse_bool(row["include"]),
                    subject=subject,
                    roi=roi,
                    day=day,
                    file_path=file_path.resolve(),
                    relative_path=str(row.get("relative_path") or file_path),
                    parse_status="parsed" if not missing_fields else "needs_edit",
                    notes=str(row.get("notes") or ""),
                )
            )
    return records


def validate_manifest(records: list[ImageRecord]) -> list[str]:
    problems = []
    included = [r for r in records if r.include]
    if not included:
        problems.append("No included TIFF files were found.")
        return problems
    for record in included:
        if record.parse_status != "parsed" or not record.subject or not record.roi or record.day is None:
            problems.append(f"Unresolved identity: {record.relative_path}")
        if not record.file_path.is_file():
            problems.append(f"File does not exist: {record.file_path}")
    key_to_files = defaultdict(list)
    for record in included:
        if record.subject and record.roi and record.day is not None:
            key_to_files[(record.subject, record.roi, record.day)].append(record.file_path)
    for key, paths in key_to_files.items():
        if len(paths) > 1:
            problems.append(
                f"Duplicate subject/ROI/day {key}: " + " | ".join(str(p) for p in paths)
            )
    return problems


def build_pairs(
    records: list[ImageRecord], comparison_mode: str, baseline_day: int, output_root: Path
) -> tuple[list[PairRecord], list[dict]]:
    grouped: dict[tuple[str, str], dict[int, ImageRecord]] = defaultdict(dict)
    for record in records:
        if record.include and record.day is not None:
            grouped[(record.subject, record.roi)][record.day] = record

    pair_map: dict[tuple[str, str, int, int], PairRecord] = {}
    group_notes = []
    for (subject, roi), by_day in sorted(grouped.items()):
        days = sorted(by_day)
        has_baseline = baseline_day in by_day
        group_notes.append(
            {
                "subject": subject,
                "roi": roi,
                "days_available": ";".join(f"D{d}" for d in days),
                "n_days": len(days),
                "baseline_day": baseline_day,
                "baseline_present": has_baseline,
                "baseline_note": "" if has_baseline else f"D{baseline_day} missing",
            }
        )

        def add_pair(fixed_day: int, target_day: int, comparison_type: str) -> None:
            key = subject, roi, fixed_day, target_day
            if key not in pair_map:
                pair = PairRecord(
                    subject=subject,
                    roi=roi,
                    fixed_day=fixed_day,
                    target_day=target_day,
                    fixed_path=by_day[fixed_day].file_path,
                    target_path=by_day[target_day].file_path,
                )
                pair.output_dir = (
                    output_root
                    / "registrations"
                    / f"Subject_{safe_name(subject)}"
                    / f"ROI_{safe_name(roi)}"
                    / f"D{fixed_day}_to_D{target_day}"
                )
                pair_map[key] = pair
            pair_map[key].comparison_types.add(comparison_type)

        if comparison_mode in {"both", "baseline"} and has_baseline:
            for target_day in days:
                if target_day > baseline_day:
                    add_pair(baseline_day, target_day, "baseline")
        if comparison_mode in {"both", "sequential"}:
            for fixed_day, target_day in zip(days[:-1], days[1:]):
                add_pair(fixed_day, target_day, "sequential")

    return sorted(pair_map.values(), key=lambda p: (natural_key(p.subject), natural_key(p.roi), p.fixed_day, p.target_day)), group_notes


def write_csv(path: Path, rows: Sequence[dict], preferred_columns: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(preferred_columns or [])
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    if not columns:
        columns = ["status"]
        rows = [{"status": "no rows"}]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_registration(pair: PairRecord, args: argparse.Namespace, log_dir: Path) -> tuple[str, str, float]:
    assert pair.output_dir is not None
    summary_path = pair.output_dir / "summary.json"
    if args.resume and summary_path.is_file():
        try:
            with summary_path.open("r", encoding="utf-8") as f:
                summary = json.load(f)
            required_files = (
                "displacement_magnitude_um.tif",
                "rigid_displacement_magnitude_um.tif",
                "combined_displacement_magnitude_um.tif",
            )
            uses_residual_convention = (
                int(summary.get("output_convention_version", 0)) >= 2
                and summary.get("primary_displacement_component")
                == "residual_nonrigid_after_rigid_correction"
            )
            if (
                "dice_after" in summary
                and uses_residual_convention
                and all((pair.output_dir / name).is_file() for name in required_files)
            ):
                return "reused", "", 0.0
        except Exception:
            pass

    pair.output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(args.registration_script.resolve()),
        str(pair.fixed_path),
        str(pair.target_path),
        "--output-dir",
        str(pair.output_dir),
        "--spacing-zyx",
        *[str(v) for v in args.spacing_zyx],
        "--vessel-value",
        str(args.vessel_value),
        "--mode",
        args.mode,
        "--registration-spacing-um",
        str(args.registration_spacing_um),
        "--distance-clip-um",
        str(args.distance_clip_um),
        "--support-radius-um",
        str(args.support_radius_um),
        "--demons-iterations",
        *[str(v) for v in args.demons_iterations],
        "--demons-smoothing",
        str(args.demons_smoothing),
        "--max-update-step-um",
        str(args.max_update_step_um),
        "--overwrite",
    ]
    if args.no_rigid:
        cmd.append("--no-rigid")
    started = time.perf_counter()
    completed = subprocess.run(cmd, text=True, capture_output=True)
    elapsed = time.perf_counter() - started
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{pair.pair_id}.log"
    log_path.write_text(
        "COMMAND\n" + subprocess.list2cmdline(cmd) + "\n\nSTDOUT\n" + completed.stdout + "\n\nSTDERR\n" + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0 or not summary_path.is_file():
        message = completed.stderr.strip() or completed.stdout.strip() or f"Exit code {completed.returncode}"
        return "failed", message[-4000:], elapsed
    return "completed", "", elapsed


def finite_stats(values: np.ndarray, prefix: str) -> dict:
    """Return descriptive statistics without making an unnecessary float64 copy.

    The registration outputs are normally float32.  Converting a full-resolution
    supported region to float64 doubled the peak memory used by the old batch
    reader.  ``values`` is already a one-dimensional copy made by boolean
    indexing, so it is safe to let NumPy reuse that buffer while calculating
    percentiles.
    """
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError(f"{prefix}: expected a numeric TIFF, got dtype {values.dtype}")
    finite = np.isfinite(values)
    if not bool(np.all(finite)):
        values = values[finite]
    elif values.ndim != 1:
        values = values.reshape(-1)
    if values.size == 0:
        return {f"{prefix}_{name}": float("nan") for name in ("mean", "sd", "q05", "q25", "median", "q75", "q95", "max")}
    q05, q25, q50, q75, q95 = np.percentile(
        values,
        (5, 25, 50, 75, 95),
        overwrite_input=bool(values.flags.owndata),
    )
    return {
        f"{prefix}_mean": float(np.mean(values, dtype=np.float64)),
        f"{prefix}_sd": float(np.std(values, dtype=np.float64)),
        f"{prefix}_q05": float(q05),
        f"{prefix}_q25": float(q25),
        f"{prefix}_median": float(q50),
        f"{prefix}_q75": float(q75),
        f"{prefix}_q95": float(q95),
        f"{prefix}_max": float(np.max(values)),
    }


def load_scalar_tiff(path: Path) -> np.ndarray:
    """Open one scalar 3-D TIFF, preferring a disk-backed memory map.

    Pair outputs can be hundreds of megabytes at 1-um registration spacing.
    ``tifffile.memmap`` avoids copying the complete image into RAM when the TIFF
    layout permits it.  TIFF variants that cannot be memory-mapped fall back to
    the regular reader.  The caller must keep only one returned result volume
    alive at a time.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Required pair output is missing: {path}")
    try:
        array = tifffile.memmap(path, mode="r")
    except (OSError, ValueError, TypeError):
        array = tifffile.imread(path)
    array = np.squeeze(array)
    if array.ndim != 3:
        raise ValueError(f"{path.name}: expected a scalar 3-D TIFF, got shape {array.shape}")
    return array


def load_pair_metrics(pair: PairRecord, run_status: str, runtime_s: float) -> dict:
    """Read one saved registration and calculate its batch-level measurements.

    This function deliberately reads and summarizes one result TIFF at a time.
    The previous implementation retained ten full 3-D arrays simultaneously;
    that was harmless on a coarse grid but could exhaust RAM at full resolution.
    A memory failure happened *after* registration, so the old controller then
    mislabeled an otherwise valid saved registration as a failed pair.
    """
    assert pair.output_dir is not None
    with (pair.output_dir / "summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)
    row = pair.as_dict()
    row.update({"run_status": run_status, "runtime_seconds": runtime_s})
    row.update(summary)
    support_source = load_scalar_tiff(pair.output_dir / "vessel_support_mask.tif")
    support = np.asarray(support_source > 0, dtype=bool)
    support_shape = support.shape
    supported_voxels = int(np.count_nonzero(support))
    del support_source
    if supported_voxels == 0:
        raise ValueError(f"{pair.pair_id}: vessel support mask contains no supported voxels")

    # Existing displacement filenames contain the residual NON-RIGID field and
    # remain the primary biological measurements.  Rigid and combined outputs
    # are summarized separately.  Only one large result volume is resident at
    # any moment, which keeps full-resolution batch aggregation practical.
    array_files = (
        ("dx_um", "displacement_dx_um.tif"),
        ("dy_um", "displacement_dy_um.tif"),
        ("dz_um", "displacement_dz_um.tif"),
        ("displacement_um", "displacement_magnitude_um.tif"),
        ("rigid_dx_um", "rigid_displacement_dx_um.tif"),
        ("rigid_dy_um", "rigid_displacement_dy_um.tif"),
        ("rigid_dz_um", "rigid_displacement_dz_um.tif"),
        ("rigid_displacement_um", "rigid_displacement_magnitude_um.tif"),
        ("combined_displacement_um", "combined_displacement_magnitude_um.tif"),
        ("jacobian", "jacobian_determinant.tif"),
    )
    for prefix, filename in array_files:
        array = load_scalar_tiff(pair.output_dir / filename)
        if array.shape != support.shape:
            raise ValueError(
                f"{pair.pair_id}: {filename} shape {array.shape} differs from "
                f"support-mask shape {support_shape}"
            )
        supported_values = np.asarray(array[support])
        row.update(finite_stats(supported_values, prefix))
        if prefix == "jacobian":
            # These are exact linear conversions of the statistics already
            # calculated above; no second full-size Jacobian copy is needed.
            row["volume_change_percent_mean"] = float(
                100.0 * (row["jacobian_mean"] - 1.0)
            )
            row["volume_change_percent_median"] = float(
                100.0 * (row["jacobian_median"] - 1.0)
            )
        del supported_values, array
    del support
    row["dice_improvement"] = float(row["dice_after"] - row["dice_before"])
    row["dice_rigid_improvement"] = float(row["dice_after_rigid"] - row["dice_before"])
    row["dice_nonrigid_improvement_after_rigid"] = float(
        row["dice_after"] - row["dice_after_rigid"]
    )
    baseline_volume = float(row.get("baseline_vessel_volume_um3", float("nan")))
    target_volume = float(row.get("target_vessel_volume_um3", float("nan")))
    row["target_to_baseline_vessel_volume_ratio"] = (
        target_volume / baseline_volume if baseline_volume > 0 else float("nan")
    )
    row["qc_registration_figure"] = str(pair.output_dir / "01_registration_QC.png")
    row["deformation_heatmap_figure"] = str(pair.output_dir / "02_deformation_heatmaps.png")
    row["rigid_correction_figure"] = str(pair.output_dir / "03_rigid_correction_QC.png")
    return row


def assign_qc(row: dict, args: argparse.Namespace) -> tuple[str, list[str]]:
    reasons = []
    severe = []
    dice_after = float(row.get("dice_after", float("nan")))
    dice_improvement = float(row.get("dice_improvement", float("nan")))
    support_fraction = float(row.get("supported_voxel_fraction", float("nan")))
    folding = float(row.get("fraction_nonpositive_jacobian_supported", float("nan")))
    p95 = float(row.get("displacement_um_q95", row.get("p95_displacement_um_supported", float("nan"))))
    volume_ratio = float(row.get("target_to_baseline_vessel_volume_ratio", float("nan")))
    if not np.isfinite(dice_after):
        severe.append("Dice missing")
    elif dice_after < args.qc_dice_after_min:
        reasons.append(f"Dice after {dice_after:.3f} < {args.qc_dice_after_min:.3f}")
        if dice_after < min(0.45, args.qc_dice_after_min):
            severe.append("Very low Dice")
    if np.isfinite(dice_improvement) and dice_improvement < args.qc_dice_improvement_min:
        reasons.append(
            f"Dice improvement {dice_improvement:.3f} < {args.qc_dice_improvement_min:.3f}"
        )
    if not np.isfinite(support_fraction) or support_fraction < args.qc_supported_fraction_min:
        reasons.append(f"Supported fraction {support_fraction:.3f} below threshold")
    if not np.isfinite(folding) or folding > args.qc_nonpositive_j_max:
        reasons.append(f"Non-positive Jacobian fraction {folding:.5f} above threshold")
        if np.isfinite(folding) and folding > max(0.01, args.qc_nonpositive_j_max):
            severe.append("Substantial field folding")
    if np.isfinite(p95) and p95 > args.qc_p95_displacement_max_um:
        reasons.append(f"P95 displacement {p95:.2f} um above threshold")
    if not np.isfinite(volume_ratio) or not (
        args.qc_vessel_volume_ratio_min <= volume_ratio <= args.qc_vessel_volume_ratio_max
    ):
        reasons.append(f"Vessel-volume ratio {volume_ratio:.3f} outside threshold")
    if severe:
        return "FAIL", reasons + severe
    if reasons:
        return "REVIEW", reasons
    return "PASS", []


def expand_comparison_rows(pair_metrics: list[dict]) -> list[dict]:
    rows = []
    for row in pair_metrics:
        types = str(row.get("comparison_types", "")).split(";")
        for comparison_type in [v for v in types if v]:
            expanded = dict(row)
            expanded["comparison_type"] = comparison_type
            expanded["comparison_label"] = (
                f"D{row['fixed_day']}→D{row['target_day']}"
            )
            expanded["analysis_day"] = row["target_day"]
            rows.append(expanded)
    return rows


def aggregate_roi_timepoints(comparison_rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in comparison_rows:
        key = (row["comparison_type"], int(row["target_day"]))
        groups[key].append(row)
    output = []
    for (comparison_type, day), rows in sorted(groups.items()):
        result = {
            "comparison_type": comparison_type,
            "target_day": day,
            "n_pairs": len(rows),
            "n_pass": sum(r.get("qc_status") == "PASS" for r in rows),
            "n_review": sum(r.get("qc_status") == "REVIEW" for r in rows),
            "n_fail": sum(r.get("qc_status") == "FAIL" for r in rows),
        }
        for source, label in (
            ("displacement_um_median", "median_displacement_um"),
            ("displacement_um_q95", "p95_displacement_um"),
            ("rigid_displacement_um_median", "median_rigid_correction_um"),
            ("combined_displacement_um_median", "median_combined_displacement_um"),
            ("jacobian_median", "median_jacobian"),
            ("volume_change_percent_median", "median_volume_change_percent"),
            ("dice_after_rigid", "dice_after_rigid"),
            ("dice_after", "dice_after"),
        ):
            values = np.asarray([r.get(source, np.nan) for r in rows], dtype=float)
            values = values[np.isfinite(values)]
            result[f"{label}_group_median"] = float(np.median(values)) if values.size else float("nan")
            result[f"{label}_group_q25"] = float(np.percentile(values, 25)) if values.size else float("nan")
            result[f"{label}_group_q75"] = float(np.percentile(values, 75)) if values.size else float("nan")
        output.append(result)
    return output


def plot_longitudinal(
    rows: list[dict], comparison_type: str, metric: str, ylabel: str, output: Path
) -> None:
    selected = [r for r in rows if r["comparison_type"] == comparison_type]
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    groups = defaultdict(list)
    for row in selected:
        groups[(row["subject"], row["roi"])].append(row)
    for (subject, roi), values in sorted(groups.items()):
        values = sorted(values, key=lambda r: int(r["target_day"]))
        x = [int(r["target_day"]) for r in values]
        y = [float(r.get(metric, np.nan)) for r in values]
        status = [r.get("qc_status", "") for r in values]
        ax.plot(x, y, marker="o", linewidth=1.2, alpha=0.75, label=f"{subject}, ROI {roi}")
        for xx, yy, ss in zip(x, y, status):
            if ss != "PASS" and np.isfinite(yy):
                ax.scatter([xx], [yy], marker="x", s=60, color="#C00000", zorder=5)
    ax.set_xlabel("Target imaging day")
    ax.set_ylabel(ylabel)
    title_type = "D1-based" if comparison_type == "baseline" else "Sequential"
    ax.set_title(f"{title_type} {ylabel.lower()}")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7)
    if 0 < len(groups) <= 12:
        ax.legend(loc="best", fontsize=8, frameon=False)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def plot_registration_qc(rows: list[dict], output: Path) -> None:
    ordered = sorted(rows, key=lambda r: (natural_key(str(r["subject"])), natural_key(str(r["roi"])), int(r["fixed_day"]), int(r["target_day"])))
    labels = [f"{r['subject']} R{r['roi']} D{r['fixed_day']}→D{r['target_day']}" for r in ordered]
    before = np.asarray([r.get("dice_before", np.nan) for r in ordered], dtype=float)
    after = np.asarray([r.get("dice_after", np.nan) for r in ordered], dtype=float)
    y = np.arange(len(ordered))
    height = max(5.0, 0.35 * len(ordered) + 1.5)
    fig, ax = plt.subplots(figsize=(10, height), constrained_layout=True)
    for i, (b, a) in enumerate(zip(before, after)):
        color = "#2F75B5" if ordered[i].get("qc_status") == "PASS" else "#C55A11"
        ax.plot([b, a], [i, i], color="#B7B7B7", linewidth=1)
        ax.scatter([b], [i], color="#A5A5A5", s=28, label="Before" if i == 0 else None)
        ax.scatter([a], [i], color=color, s=36, label="After" if i == 0 else None)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Vessel-mask Dice")
    ax.set_title("Registration overlap before and after")
    ax.grid(axis="x", color="#E7E6E6", linewidth=0.7)
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(output, dpi=220)
    plt.close(fig)


def plot_component_medians(rows: list[dict], comparison_type: str, output: Path) -> None:
    selected = [r for r in rows if r["comparison_type"] == comparison_type]
    components = (("dx_um_median", "DX"), ("dy_um_median", "DY"), ("dz_um_median", "DZ"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    groups = _group_rows(selected)
    for ax, (metric, label) in zip(axes, components):
        for (subject, roi), values in sorted(groups.items()):
            values = sorted(values, key=lambda r: int(r["target_day"]))
            ax.plot(
                [int(r["target_day"]) for r in values],
                [r.get(metric, np.nan) for r in values],
                marker="o",
                linewidth=1.0,
                alpha=0.7,
                label=f"{subject}, ROI {roi}",
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Target imaging day")
        ax.set_ylabel(f"Median {label} (um)")
        ax.set_title(label)
        ax.grid(axis="y", color="#E7E6E6", linewidth=0.6)
    title_type = "D1-based" if comparison_type == "baseline" else "Sequential"
    fig.suptitle(f"{title_type} residual non-rigid displacement components", fontsize=15)
    if 0 < len(groups) <= 10:
        axes[-1].legend(frameon=False, fontsize=8, loc="best")
    fig.savefig(output, dpi=220)
    plt.close(fig)


def plot_summary_figure(rows: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    before = np.asarray([r.get("dice_before", np.nan) for r in rows], dtype=float)
    after = np.asarray([r.get("dice_after", np.nan) for r in rows], dtype=float)
    for b, a in zip(before, after):
        axes[0, 0].plot([0, 1], [b, a], color="#B7B7B7", linewidth=0.8, alpha=0.7)
    axes[0, 0].scatter(np.zeros_like(before), before, color="#A5A5A5", s=22)
    axes[0, 0].scatter(np.ones_like(after), after, color="#2F75B5", s=22)
    axes[0, 0].set_xticks([0, 1], ["Before", "After"])
    axes[0, 0].set_ylabel("Dice")
    axes[0, 0].set_title("Registration overlap")
    axes[0, 0].set_ylim(0, 1.02)

    colors = {"baseline": "#2F75B5", "sequential": "#ED7D31"}
    for comparison_type in ("baseline", "sequential"):
        selected = [r for r in rows if r["comparison_type"] == comparison_type]
        days = sorted({int(r["target_day"]) for r in selected})
        medians = []
        q25 = []
        q75 = []
        for day in days:
            vals = np.asarray(
                [r.get("displacement_um_median", np.nan) for r in selected if int(r["target_day"]) == day],
                dtype=float,
            )
            vals = vals[np.isfinite(vals)]
            medians.append(float(np.median(vals)) if vals.size else np.nan)
            q25.append(float(np.percentile(vals, 25)) if vals.size else np.nan)
            q75.append(float(np.percentile(vals, 75)) if vals.size else np.nan)
        if days:
            axes[0, 1].plot(days, medians, marker="o", color=colors[comparison_type], label=comparison_type)
            axes[0, 1].fill_between(days, q25, q75, color=colors[comparison_type], alpha=0.15)
    axes[0, 1].set_xlabel("Target imaging day")
    axes[0, 1].set_ylabel("Median residual non-rigid displacement (um)")
    axes[0, 1].set_title("Residual non-rigid displacement over time")
    axes[0, 1].legend(frameon=False)

    baseline = [r for r in rows if r["comparison_type"] == "baseline"]
    for (subject, roi), values in _group_rows(baseline).items():
        values = sorted(values, key=lambda r: int(r["target_day"]))
        axes[1, 0].plot(
            [int(r["target_day"]) for r in values],
            [r.get("volume_change_percent_median", np.nan) for r in values],
            marker="o",
            linewidth=1,
            alpha=0.7,
        )
    axes[1, 0].axhline(0, color="black", linewidth=0.8)
    axes[1, 0].set_xlabel("Target imaging day")
    axes[1, 0].set_ylabel("Median local volume change (%)")
    axes[1, 0].set_title("D1-based local expansion or compression")

    counts = Counter(r.get("qc_status", "UNKNOWN") for r in rows)
    labels = [name for name in ("PASS", "REVIEW", "FAIL") if counts[name] > 0]
    values = [counts[name] for name in labels]
    palette = {"PASS": "#70AD47", "REVIEW": "#FFC000", "FAIL": "#C00000"}
    axes[1, 1].bar(labels, values, color=[palette[name] for name in labels])
    axes[1, 1].set_ylabel("Comparison rows")
    axes[1, 1].set_title("QC classification")
    for i, value in enumerate(values):
        axes[1, 1].text(i, value, str(value), ha="center", va="bottom")
    for ax in axes.ravel():
        ax.grid(axis="y", color="#E7E6E6", linewidth=0.6)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def plot_rigid_correction_summary(rows: list[dict], output: Path) -> None:
    """Summarize imaging repositioning separately from tissue deformation.

    ``rows`` contains unique physical registrations, not expanded baseline and
    sequential analysis rows. D1-to-D2 is therefore counted once.
    """
    ordered = sorted(
        rows,
        key=lambda r: (
            natural_key(str(r["subject"])),
            natural_key(str(r["roi"])),
            int(r["fixed_day"]),
            int(r["target_day"]),
        ),
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    # A. How much overlap is recovered by the global correction, and how much
    # additional overlap is recovered by local deformation?
    for row in ordered:
        values = [
            float(row.get("dice_before", np.nan)),
            float(row.get("dice_after_rigid", np.nan)),
            float(row.get("dice_after", np.nan)),
        ]
        axes[0, 0].plot((0, 1, 2), values, color="#9EADBA", linewidth=0.8, alpha=0.55)
    axes[0, 0].set_xticks((0, 1, 2), ("Before", "Rigid", "Final"))
    axes[0, 0].set_ylabel("Vessel-mask Dice")
    axes[0, 0].set_title("A  Overlap gained at each registration stage")
    axes[0, 0].set_ylim(0, 1.02)

    days = sorted({int(r["target_day"]) for r in ordered})
    translation_by_day = [
        [
            float(r.get("rigid_translation_magnitude_um", np.nan))
            for r in ordered
            if int(r["target_day"]) == day
        ]
        for day in days
    ]
    rotation_by_day = [
        [
            float(r.get("rigid_rotation_magnitude_deg", np.nan))
            for r in ordered
            if int(r["target_day"]) == day
        ]
        for day in days
    ]
    for ax, data, title, ylabel in (
        (axes[0, 1], translation_by_day, "B  Rigid translation", "Translation magnitude (um)"),
        (axes[1, 0], rotation_by_day, "C  Rigid rotation", "Rotation magnitude (degrees)"),
    ):
        clean = [np.asarray(v, dtype=float)[np.isfinite(v)] for v in data]
        try:
            ax.boxplot(clean, tick_labels=[f"D{d}" for d in days], showfliers=False)
        except TypeError:  # Matplotlib before 3.9 used ``labels``.
            ax.boxplot(clean, labels=[f"D{d}" for d in days], showfliers=False)
        for position, values in enumerate(clean, start=1):
            if values.size:
                offsets = np.linspace(-0.08, 0.08, values.size)
                ax.scatter(
                    np.full(values.size, position) + offsets,
                    values,
                    s=24,
                    color="#2F75B5",
                    alpha=0.72,
                    zorder=3,
                )
        ax.set_xlabel("Target imaging day")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    rigid_median = np.asarray(
        [r.get("rigid_displacement_um_median", np.nan) for r in ordered], dtype=float
    )
    residual_median = np.asarray(
        [r.get("displacement_um_median", np.nan) for r in ordered], dtype=float
    )
    valid = np.isfinite(rigid_median) & np.isfinite(residual_median)
    axes[1, 1].scatter(
        rigid_median[valid],
        residual_median[valid],
        s=34,
        color="#C55A11",
        alpha=0.75,
    )
    axes[1, 1].set_xlabel("Median rigid correction (um)")
    axes[1, 1].set_ylabel("Median residual non-rigid displacement (um)")
    axes[1, 1].set_title("D  Rigid correction versus residual deformation")

    for ax in axes.ravel():
        ax.grid(axis="y", color="#E7E6E6", linewidth=0.6)
    fig.suptitle("Rigid correction separated from residual tissue deformation", fontsize=16)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _group_rows(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(str(row["subject"]), str(row["roi"]))].append(row)
    return groups


def excel_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def add_table_sheet(workbook: Workbook, name: str, rows: Sequence[dict]) -> None:
    ws = workbook.create_sheet(name)
    ws.sheet_view.showGridLines = False
    if not rows:
        ws["A1"] = "No records"
        return
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    ws.append(columns)
    for row in rows:
        ws.append([excel_safe(row.get(col)) for col in columns])
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for col_index, column in enumerate(columns, start=1):
        sample = [str(column)] + [str(excel_safe(row.get(column)) or "") for row in rows[:100]]
        width = min(45, max(10, max(len(value) for value in sample) + 2))
        ws.column_dimensions[get_column_letter(col_index)].width = width
    if "qc_status" in columns:
        status_col = columns.index("qc_status") + 1
        fills = {
            "PASS": PatternFill("solid", fgColor="E2F0D9"),
            "REVIEW": PatternFill("solid", fgColor="FFF2CC"),
            "FAIL": PatternFill("solid", fgColor="F4CCCC"),
        }
        for row_index in range(2, ws.max_row + 1):
            cell = ws.cell(row_index, status_col)
            if cell.value in fills:
                cell.fill = fills[cell.value]
                cell.font = Font(name="Arial", size=10, bold=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Arial", size=9)
            cell.alignment = Alignment(vertical="center")


def create_excel_report(
    path: Path,
    pair_metrics: list[dict],
    comparison_rows: list[dict],
    image_rows: list[dict],
    group_notes: list[dict],
    qc_rows: list[dict],
    failures: list[dict],
    aggregate_rows: list[dict],
    parameters: dict,
    summary_figure: Path | None,
) -> None:
    wb = Workbook()
    default = wb.active
    wb.remove(default)
    ws = wb.create_sheet("Summary")
    ws.sheet_view.showGridLines = False
    ws["A2"] = "Longitudinal distance-field registration"
    ws["A2"].font = Font(name="Arial", size=15, bold=True, color="1F1F1F")
    ws["A4"] = "Unique image stacks"
    ws["B4"] = len([r for r in image_rows if str(r.get("include", "")).lower() == "yes"])
    ws["A5"] = "Unique registration pairs"
    ws["B5"] = len(pair_metrics)
    ws["A6"] = "Baseline analysis rows"
    ws["B6"] = sum(r.get("comparison_type") == "baseline" for r in comparison_rows)
    ws["A7"] = "Sequential analysis rows"
    ws["B7"] = sum(r.get("comparison_type") == "sequential" for r in comparison_rows)
    ws["A8"] = "PASS"
    ws["B8"] = sum(r.get("qc_status") == "PASS" for r in pair_metrics)
    ws["A9"] = "REVIEW"
    ws["B9"] = sum(r.get("qc_status") == "REVIEW" for r in pair_metrics)
    ws["A10"] = "FAIL"
    ws["B10"] = sum(r.get("qc_status") == "FAIL" for r in pair_metrics)
    dice_values = np.asarray([r.get("dice_after", np.nan) for r in pair_metrics], dtype=float)
    dice_values = dice_values[np.isfinite(dice_values)]
    ws["A12"] = "Median post-registration Dice"
    ws["B12"] = float(np.median(dice_values)) if dice_values.size else None
    ws["B12"].number_format = "0.000"
    residual_values = np.asarray(
        [r.get("displacement_um_median", np.nan) for r in pair_metrics], dtype=float
    )
    residual_values = residual_values[np.isfinite(residual_values)]
    rigid_values = np.asarray(
        [r.get("rigid_displacement_um_median", np.nan) for r in pair_metrics], dtype=float
    )
    rigid_values = rigid_values[np.isfinite(rigid_values)]
    ws["A13"] = "Median residual non-rigid displacement (um)"
    ws["B13"] = float(np.median(residual_values)) if residual_values.size else None
    ws["B13"].number_format = "0.000"
    ws["A14"] = "Median rigid correction (um)"
    ws["B14"] = float(np.median(rigid_values)) if rigid_values.size else None
    ws["B14"].number_format = "0.000"
    ws["A16"] = (
        "Primary displacement outputs describe residual non-rigid deformation after rigid "
        "correction. Inspect both the registration overlay and the separate rigid QC figure."
    )
    ws["A16"].font = Font(name="Arial", size=9, italic=True, color="595959")
    ws["A16"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[16].height = 36
    ws.column_dimensions["A"].width = 42
    ws.column_dimensions["B"].width = 16
    for row in range(4, 15):
        ws.cell(row, 1).font = Font(name="Arial", size=10)
        ws.cell(row, 2).font = Font(name="Arial", size=10, bold=True)
    if summary_figure and summary_figure.is_file():
        image = ExcelImage(str(summary_figure))
        image.width = 840
        image.height = 580
        ws.add_image(image, "A18")
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_area = "A1:O48"

    add_table_sheet(wb, "Pair metrics", pair_metrics)
    add_table_sheet(wb, "Longitudinal", comparison_rows)
    add_table_sheet(wb, "Day summary", aggregate_rows)
    add_table_sheet(wb, "QC review", qc_rows)
    add_table_sheet(wb, "Image manifest", image_rows)
    add_table_sheet(wb, "ROI availability", group_notes)
    add_table_sheet(wb, "Failures", failures)
    add_table_sheet(wb, "Parameters", [{"parameter": k, "value": excel_safe(v)} for k, v in parameters.items()])
    wb.save(path)
    # Reopen once to verify the produced workbook is readable.
    check = load_workbook(path, read_only=True, data_only=False)
    required_sheets = {"Summary", "Pair metrics", "Longitudinal", "QC review", "Image manifest"}
    missing = required_sheets.difference(check.sheetnames)
    check.close()
    if missing:
        raise RuntimeError(f"Excel verification failed. Missing sheets: {sorted(missing)}")


def parameters_dict(args: argparse.Namespace) -> dict:
    return {
        "input_root": str(args.input_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "registration_script": str(args.registration_script.resolve()),
        "comparison_mode": args.comparison_mode,
        "baseline_day": args.baseline_day,
        "spacing_zyx_um": list(args.spacing_zyx),
        "vessel_value": args.vessel_value,
        "registration_mode": args.mode,
        "primary_displacement_component": "residual_nonrigid_after_rigid_correction",
        "output_convention_version": 2,
        "registration_spacing_um": args.registration_spacing_um,
        "distance_clip_um": args.distance_clip_um,
        "support_radius_um": args.support_radius_um,
        "demons_iterations": list(args.demons_iterations),
        "demons_smoothing": args.demons_smoothing,
        "max_update_step_um": args.max_update_step_um,
        "rigid_enabled": not args.no_rigid,
        "qc_dice_after_min": args.qc_dice_after_min,
        "qc_dice_improvement_min": args.qc_dice_improvement_min,
        "qc_supported_fraction_min": args.qc_supported_fraction_min,
        "qc_nonpositive_j_max": args.qc_nonpositive_j_max,
        "qc_p95_displacement_max_um": args.qc_p95_displacement_max_um,
        "qc_vessel_volume_ratio_min": args.qc_vessel_volume_ratio_min,
        "qc_vessel_volume_ratio_max": args.qc_vessel_volume_ratio_max,
    }


def main() -> int:
    args = choose_root_with_gui(parse_args())
    args.input_root = args.input_root.resolve()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifests_dir = args.output_root / "manifests"
    tables_dir = args.output_root / "tables"
    figures_dir = args.output_root / "figures"
    logs_dir = args.output_root / "logs"
    for folder in (manifests_dir, tables_dir, figures_dir, logs_dir):
        folder.mkdir(parents=True, exist_ok=True)

    if args.manifest_csv:
        images = load_manifest(args.manifest_csv, args.input_root)
    else:
        images = discover_images(args)
    image_rows = [record.as_dict() for record in images]
    manifest_path = manifests_dir / "image_manifest.csv"
    write_csv(manifest_path, image_rows)
    problems = validate_manifest(images)
    if problems:
        write_csv(manifests_dir / "manifest_problems.csv", [{"problem": p} for p in problems])
        print("\nImage discovery requires review.")
        print(f"Edit: {manifest_path}")
        for problem in problems[:20]:
            print(" - " + problem)
        if len(problems) > 20:
            print(f" ... and {len(problems) - 20} more")
        return 2

    pairs, group_notes = build_pairs(
        images, args.comparison_mode, args.baseline_day, args.output_root
    )
    pair_rows = [pair.as_dict() for pair in pairs]
    write_csv(manifests_dir / "pair_manifest.csv", pair_rows)
    write_csv(manifests_dir / "roi_day_availability.csv", group_notes)
    parameters = parameters_dict(args)
    (args.output_root / "batch_run_config.json").write_text(
        json.dumps(parameters, indent=2, allow_nan=True), encoding="utf-8"
    )

    print(f"Discovered {len(images)} images across {len(group_notes)} subject-ROI groups.")
    print(f"Built {len(pairs)} unique registration pairs.")
    if args.discover_only:
        print(f"Discovery files: {manifests_dir}")
        return 0
    if not pairs:
        raise ValueError("No registration pairs were generated. Check available days and comparison mode.")
    if not args.registration_script.is_file():
        raise FileNotFoundError(
            f"Registration script not found: {args.registration_script}. Place both scripts together "
            "or set --registration-script."
        )

    pair_metrics = []
    failures = []
    registrations_completed_or_reused = 0
    for index, pair in enumerate(pairs, start=1):
        print(
            f"[{index}/{len(pairs)}] {pair.subject}, ROI {pair.roi}, "
            f"D{pair.fixed_day}->D{pair.target_day}"
        )
        status, error, runtime_s = run_registration(pair, args, logs_dir)
        if status == "failed":
            failures.append(
                {
                    **pair.as_dict(),
                    "run_status": status,
                    "runtime_seconds": runtime_s,
                    "error": error,
                }
            )
            print("  FAILED: " + error.splitlines()[-1][:300])
            if args.stop_on_error:
                break
            continue
        registrations_completed_or_reused += 1
        try:
            row = load_pair_metrics(pair, status, runtime_s)
            qc_status, qc_reasons = assign_qc(row, args)
            row["qc_status"] = qc_status
            row["qc_reasons"] = " | ".join(qc_reasons)
            pair_metrics.append(row)
            print(
                f"  {status.upper()}, Dice {row['dice_before']:.3f}->"
                f"{row['dice_after_rigid']:.3f}->{row['dice_after']:.3f}, "
                f"median rigid correction {row['rigid_displacement_um_median']:.3f} um, "
                f"median residual non-rigid displacement {row['displacement_um_median']:.3f} um, "
                f"QC {qc_status}"
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            failures.append(
                {
                    **pair.as_dict(),
                    "run_status": "aggregation_failed",
                    "runtime_seconds": runtime_s,
                    "error": error_text,
                }
            )
            print("  RESULT AGGREGATION FAILED: " + error_text[:500])
            print(
                "  The registration files remain saved and can be reused on the next run."
            )
            if args.stop_on_error:
                raise

        # Save progress after every pair so a stopped run remains recoverable.
        write_csv(tables_dir / "batch_pair_metrics.csv", pair_metrics)
        write_csv(tables_dir / "batch_failures.csv", failures)

    comparison_rows = expand_comparison_rows(pair_metrics)
    qc_rows = [row for row in pair_metrics if row.get("qc_status") != "PASS"]
    aggregate_rows = aggregate_roi_timepoints(comparison_rows)
    write_csv(tables_dir / "batch_pair_metrics.csv", pair_metrics)
    write_csv(tables_dir / "batch_longitudinal_comparisons.csv", comparison_rows)
    write_csv(tables_dir / "batch_day_summary.csv", aggregate_rows)
    write_csv(tables_dir / "batch_qc_review.csv", qc_rows)
    write_csv(tables_dir / "batch_failures.csv", failures)

    if pair_metrics:
        plot_registration_qc(pair_metrics, figures_dir / "01_registration_Dice_QC.png")
        plot_rigid_correction_summary(
            pair_metrics, figures_dir / "07_rigid_correction_summary.png"
        )
    if comparison_rows:
        plot_summary_figure(comparison_rows, figures_dir / "02_batch_summary.png")
        for comparison_type in ("baseline", "sequential"):
            if any(r["comparison_type"] == comparison_type for r in comparison_rows):
                plot_longitudinal(
                    comparison_rows,
                    comparison_type,
                    "displacement_um_median",
                    "Median residual non-rigid displacement (um)",
                    figures_dir / f"03_{comparison_type}_median_displacement.png",
                )
                plot_longitudinal(
                    comparison_rows,
                    comparison_type,
                    "displacement_um_q95",
                    "P95 residual non-rigid displacement (um)",
                    figures_dir / f"04_{comparison_type}_p95_displacement.png",
                )
                plot_longitudinal(
                    comparison_rows,
                    comparison_type,
                    "volume_change_percent_median",
                    "Median local volume change (%)",
                    figures_dir / f"05_{comparison_type}_volume_change.png",
                )
                plot_component_medians(
                    comparison_rows,
                    comparison_type,
                    figures_dir / f"06_{comparison_type}_displacement_components.png",
                )

    excel_path = args.output_root / "batch_longitudinal_registration_report.xlsx"
    create_excel_report(
        excel_path,
        pair_metrics,
        comparison_rows,
        image_rows,
        group_notes,
        qc_rows,
        failures,
        aggregate_rows,
        parameters,
        figures_dir / "02_batch_summary.png",
    )

    print("\nBatch processing finished.")
    print(f"Excel report: {excel_path}")
    print(f"CSV tables: {tables_dir}")
    print(f"Figures: {figures_dir}")
    print(f"Pair results: {args.output_root / 'registrations'}")
    registration_failures = sum(
        row.get("run_status") == "failed" for row in failures
    )
    aggregation_failures = sum(
        row.get("run_status") == "aggregation_failed" for row in failures
    )
    print(
        "Registrations completed or reused: "
        f"{registrations_completed_or_reused}"
    )
    print(f"Pairs successfully analyzed: {len(pair_metrics)}")
    print(f"Registration failures: {registration_failures}")
    print(f"Result-aggregation failures: {aggregation_failures}")
    if failures:
        print(f"Failure details: {tables_dir / 'batch_failures.csv'}")
    return 0 if not failures else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
