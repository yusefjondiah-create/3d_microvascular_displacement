#!/usr/bin/env python3
r"""
Longitudinal statistical analysis for distance-field vessel registration outputs.

The program recursively finds registration result folders containing
``summary.json`` from ``distance_field_vessel_registration.py``. It creates:

1. One ROI-level table per registered image pair.
2. Mouse-level summaries, using the median across ROIs.
3. Cumulative analysis: D1->D2, D1->D3, D1->D4.
4. Consecutive analysis: D1->D2, D2->D3, D3->D4.
5. Exploratory axis, Jacobian burden, QC, and ROI-consistency analyses.
6. Publication figures in PNG and TIFF formats.
7. Statistical tables, mixed-model summaries, and an HTML interpretation report.

The voxel is never treated as an independent biological replicate. Voxel maps
are summarized within each vessel-support mask. The mouse remains the
biological inference unit. Nested linear mixed models are the primary
inferential analysis. They use Kenward-Roger small-sample degrees of freedom.
Mouse-level Friedman and Wilcoxon tests are retained as sensitivity analyses.

Typical use
-----------
    python longitudinal_deformation_statistics.py R:\RegistrationResults

If the folder names contain Mouse, ROI, D1, D2, and similar labels, metadata are
detected automatically. If detection is incomplete, the program writes
``metadata_template.csv``. Fill its missing cells and run again with:

    python longitudinal_deformation_statistics.py R:\RegistrationResults \
        --metadata R:\RegistrationResults\metadata_template.csv

Dependencies
------------
    python -m pip install numpy pandas scipy matplotlib tifffile

The primary mixed-model analysis also requires R plus these R packages:
    install.packages(c("lme4", "lmerTest", "pbkrtest", "emmeans"))
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    import pandas as pd
    import tifffile
    from scipy import stats
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install with:\n"
        "  python -m pip install numpy pandas scipy matplotlib tifffile\n"
        f"Original error: {exc}"
    ) from exc


VERSION = "1.3.0"
EPS = 1e-8
ARROW = "→"

COLORS = {
    "navy": "#14263D",
    "teal": "#168C95",
    "purple": "#7057A3",
    "coral": "#E8836B",
    "gray": "#8A929A",
    "light_gray": "#D9DEE3",
    "background": "#F7F8FA",
}

AXIS_COLORS = {"X": COLORS["teal"], "Y": COLORS["purple"], "Z": COLORS["coral"]}

ROI_METRICS = [
    "median_displacement_um",
    "p95_displacement_um",
    "median_abs_dx_um",
    "median_abs_dy_um",
    "median_abs_dz_um",
    "median_signed_dx_um",
    "median_signed_dy_um",
    "median_signed_dz_um",
    "jacobian_median",
    "jacobian_mean",
    "net_volume_change_percent",
    "median_abs_log_jacobian",
    "expansion_burden",
    "compression_burden",
    "nonpositive_jacobian_fraction",
]


@dataclass
class ModelResult:
    name: str
    success: bool
    formula: str
    analysis_family: str = ""
    overall_p: float = float("nan")
    overall_statistic: float = float("nan")
    overall_df: float = float("nan")
    denominator_df: float = float("nan")
    inference_method: str = ""
    outcome_label: str = ""
    summary_text: str = ""
    message: str = ""
    contrast_rows: list[dict] = field(default_factory=list)
    residuals: list[float] = field(default_factory=list)
    fitted_values: list[float] = field(default_factory=list)
    standardized_residuals: list[float] = field(default_factory=list)
    shapiro_w: float = float("nan")
    shapiro_p: float = float("nan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze nested longitudinal outputs from distance-field vessel registration."
    )
    parser.add_argument(
        "input_root",
        nargs="?",
        type=Path,
        help="Folder containing registration result folders. A folder chooser opens if omitted.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="Optional metadata CSV produced by this program or prepared manually.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Analysis output folder. Default: <input_root>/longitudinal_statistical_analysis",
    )
    parser.add_argument(
        "--expansion-threshold",
        type=float,
        default=1.001,
        help="Jacobian threshold for expansion burden. Default: 1.05",
    )
    parser.add_argument(
        "--compression-threshold",
        type=float,
        default=0.999,
        help="Jacobian threshold for compression burden. Default: 0.95",
    )
    parser.add_argument(
        "--displacement-threshold-um",
        type=float,
        default=None,
        help=(
            "Optional independently validated displacement-noise threshold. The program then "
            "calculates the fraction of supported voxels above it."
        ),
    )
    parser.add_argument(
        "--primary-baseline-day",
        type=int,
        default=1,
        help="Reference day for cumulative comparisons. Default: 1",
    )
    parser.add_argument(
        "--rscript",
        type=Path,
        default=None,
        help=(
            "Optional path to Rscript. R with lme4, lmerTest, pbkrtest, and emmeans "
            "is required for Kenward-Roger mixed-model inference."
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure resolution. Default: 300",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of files in an existing analysis output folder.",
    )
    return parser.parse_args()


def choose_input_folder() -> Path:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise SystemExit("Supply input_root on the command line.") from exc
    root = tk.Tk()
    root.withdraw()
    selected = filedialog.askdirectory(title="Choose the registration results folder")
    root.destroy()
    if not selected:
        raise SystemExit("Folder selection was cancelled.")
    return Path(selected)


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": COLORS["navy"],
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def finite_values(array: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(array)
    if mask is not None:
        if values.shape != mask.shape:
            raise ValueError(f"Map shape {values.shape} differs from support shape {mask.shape}")
        values = values[mask]
    else:
        values = values.ravel()
    return values[np.isfinite(values)]


def percentile(values: np.ndarray, q: float) -> float:
    values = values[np.isfinite(values)]
    return float(np.percentile(values, q)) if values.size else float("nan")


def load_tiff_if_present(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.squeeze(np.asarray(tifffile.imread(path)))


def clean_token(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def parse_day(text: str) -> int | None:
    normalized = re.sub(r"[_\-]+", " ", text.lower())
    matches = re.findall(r"(?:^|\s)(?:day|d)\s*0*(\d+)(?:\s|$|\.)", normalized)
    return int(matches[0]) if matches else None


def parse_two_days(text: str) -> tuple[int | None, int | None]:
    normalized = re.sub(r"[_\-]+", " ", text.lower())
    matches = re.findall(r"(?:^|\s)(?:day|d)\s*0*(\d+)(?:\s|$|\.)", normalized)
    if len(matches) >= 2:
        return int(matches[0]), int(matches[1])
    return None, None


def parse_named_id(text: str, names: Sequence[str]) -> str | None:
    normalized = text.replace("\\", "/")
    alternatives = "|".join(re.escape(name) for name in names)
    pattern = rf"(?i)(?:^|[/_\-\s])(?:{alternatives})[_\-\s]*([A-Za-z0-9]+)"
    match = re.search(pattern, normalized)
    return match.group(1) if match else None


def infer_metadata(folder: Path, summary: dict) -> dict:
    baseline_name = Path(str(summary.get("baseline_file", ""))).name
    target_name = Path(str(summary.get("target_file", ""))).name
    reference_day = parse_day(baseline_name)
    target_day = parse_day(target_name)
    if reference_day is None or target_day is None:
        ref2, target2 = parse_two_days(folder.name)
        reference_day = reference_day if reference_day is not None else ref2
        target_day = target_day if target_day is not None else target2
    path_text = str(folder)
    mouse_id = parse_named_id(path_text, ("mouse", "subject", "subj"))
    roi_id = parse_named_id(path_text, ("roi", "region"))
    return {
        "mouse_id": mouse_id,
        "roi_id": roi_id,
        "reference_day": reference_day,
        "target_day": target_day,
    }


def read_result_folder(
    folder: Path,
    input_root: Path,
    expansion_threshold: float,
    compression_threshold: float,
    displacement_threshold_um: float | None,
) -> dict:
    summary_path = folder / "summary.json"
    with summary_path.open("r", encoding="utf-8") as stream:
        summary = json.load(stream)

    inferred = infer_metadata(folder, summary)
    support_array = load_tiff_if_present(folder / "vessel_support_mask.tif")
    support = support_array.astype(bool) if support_array is not None else None
    magnitude = load_tiff_if_present(folder / "displacement_magnitude_um.tif")
    dx = load_tiff_if_present(folder / "displacement_dx_um.tif")
    dy = load_tiff_if_present(folder / "displacement_dy_um.tif")
    dz = load_tiff_if_present(folder / "displacement_dz_um.tif")
    jacobian = load_tiff_if_present(folder / "smoothed_jacobian_determinant.tif")

    row: dict[str, object] = {
        "result_dir": str(folder.resolve()),
        "relative_result_dir": str(folder.resolve().relative_to(input_root.resolve())),
        "summary_json": str(summary_path.resolve()),
        **inferred,
        "include": True,
        "exclusion_reason": "",
        "output_convention_version": summary.get("output_convention_version", np.nan),
        "mode": summary.get("mode", ""),
        "primary_displacement_component": summary.get("primary_displacement_component", ""),
        "dice_before": summary.get("dice_before", np.nan),
        "dice_after_rigid": summary.get("dice_after_rigid", np.nan),
        "dice_after": summary.get("dice_after", np.nan),
        "supported_voxel_fraction": summary.get("supported_voxel_fraction", np.nan),
        "rigid_translation_magnitude_um": summary.get(
            "rigid_translation_magnitude_um", np.nan
        ),
        "rigid_rotation_magnitude_deg": summary.get("rigid_rotation_magnitude_deg", np.nan),
    }

    if magnitude is not None and support is not None:
        vals = finite_values(magnitude, support)
        row.update(
            {
                "n_supported_voxels": int(vals.size),
                "displacement_q25_um": percentile(vals, 25),
                "median_displacement_um": percentile(vals, 50),
                "displacement_q75_um": percentile(vals, 75),
                "p95_displacement_um": percentile(vals, 95),
            }
        )
        if displacement_threshold_um is not None:
            row["displacement_burden_above_threshold"] = float(
                np.mean(vals > displacement_threshold_um)
            )
    else:
        row.update(
            {
                "n_supported_voxels": np.nan,
                "displacement_q25_um": np.nan,
                "median_displacement_um": summary.get(
                    "median_displacement_um_supported", np.nan
                ),
                "displacement_q75_um": np.nan,
                "p95_displacement_um": summary.get("p95_displacement_um_supported", np.nan),
            }
        )

    for axis_name, array in (("dx", dx), ("dy", dy), ("dz", dz)):
        if array is not None and support is not None:
            vals = finite_values(array, support)
            row[f"median_signed_{axis_name}_um"] = percentile(vals, 50)
            row[f"median_abs_{axis_name}_um"] = percentile(np.abs(vals), 50)
        else:
            row[f"median_signed_{axis_name}_um"] = np.nan
            row[f"median_abs_{axis_name}_um"] = np.nan

    if jacobian is not None and support is not None:
        vals = finite_values(jacobian, support)
        positive = vals[vals > 0]
        row.update(
            {
                "jacobian_q25": percentile(vals, 25),
                "jacobian_median": percentile(vals, 50),
                "jacobian_mean": float(np.mean(vals)),
                "jacobian_q75": percentile(vals, 75),
                "net_volume_change_percent": float(100.0 * (np.mean(vals) - 1.0)),
                "median_abs_log_jacobian": percentile(np.abs(np.log(positive)), 50),
                "expansion_burden": float(np.mean(vals > expansion_threshold)),
                "compression_burden": float(np.mean(vals < compression_threshold)),
                "nonpositive_jacobian_fraction": float(np.mean(vals <= 0)),
            }
        )
    else:
        row.update(
            {
                "jacobian_q25": summary.get("jacobian_q25_supported", np.nan),
                "jacobian_median": summary.get("jacobian_median_supported", np.nan),
                "jacobian_mean": np.nan,
                "jacobian_q75": summary.get("jacobian_q75_supported", np.nan),
                "net_volume_change_percent": np.nan,
                "median_abs_log_jacobian": np.nan,
                "expansion_burden": summary.get(
                    "fraction_expansion_J_gt_1p05_supported", np.nan
                ),
                "compression_burden": summary.get(
                    "fraction_compression_J_lt_0p95_supported", np.nan
                ),
                "nonpositive_jacobian_fraction": summary.get(
                    "fraction_nonpositive_jacobian_supported", np.nan
                ),
            }
        )
    return row


def discover_results(
    input_root: Path,
    output_dir: Path,
    expansion_threshold: float,
    compression_threshold: float,
    displacement_threshold_um: float | None,
) -> pd.DataFrame:
    summaries = sorted(
        path
        for path in input_root.rglob("summary.json")
        if output_dir.resolve() not in path.resolve().parents
    )
    if not summaries:
        raise FileNotFoundError(f"No summary.json files were found under {input_root}")
    rows = [
        read_result_folder(
            path.parent,
            input_root,
            expansion_threshold,
            compression_threshold,
            displacement_threshold_um,
        )
        for path in summaries
    ]
    return pd.DataFrame(rows)


def normalize_bool(value: object, default: bool = True) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"0", "false", "no", "n", "exclude", "excluded"}


def apply_metadata(data: pd.DataFrame, metadata_path: Path | None) -> pd.DataFrame:
    if metadata_path is None:
        return data
    metadata = pd.read_csv(metadata_path)
    key = None
    for candidate in ("result_dir", "relative_result_dir", "summary_json"):
        if candidate in metadata.columns:
            key = candidate
            break
    if key is None:
        raise ValueError(
            "Metadata CSV needs one matching column: result_dir, relative_result_dir, or summary_json"
        )
    wanted = [
        column
        for column in (
            key,
            "mouse_id",
            "roi_id",
            "reference_day",
            "target_day",
            "include",
            "exclusion_reason",
        )
        if column in metadata.columns
    ]
    overlay = metadata[wanted].copy()
    merged = data.merge(overlay, on=key, how="left", suffixes=("", "_meta"))
    for column in (
        "mouse_id",
        "roi_id",
        "reference_day",
        "target_day",
        "include",
        "exclusion_reason",
    ):
        alternate = f"{column}_meta"
        if alternate in merged.columns:
            supplied = merged[alternate].notna() & (merged[alternate].astype(str).str.strip() != "")
            merged.loc[supplied, column] = merged.loc[supplied, alternate]
            merged = merged.drop(columns=alternate)
    return merged


def write_metadata_template(data: pd.DataFrame, path: Path) -> None:
    columns = [
        "relative_result_dir",
        "result_dir",
        "mouse_id",
        "roi_id",
        "reference_day",
        "target_day",
        "include",
        "exclusion_reason",
    ]
    data[columns].to_csv(path, index=False)


def validate_metadata(data: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    for column in ("mouse_id", "roi_id", "reference_day", "target_day"):
        if column not in data.columns:
            data[column] = np.nan
    missing = (
        data["mouse_id"].map(clean_token).eq("")
        | data["roi_id"].map(clean_token).eq("")
        | pd.to_numeric(data["reference_day"], errors="coerce").isna()
        | pd.to_numeric(data["target_day"], errors="coerce").isna()
    )
    if missing.any():
        template = output_dir / "metadata_template.csv"
        write_metadata_template(data, template)
        bad = data.loc[missing, "relative_result_dir"].tolist()
        preview = "\n".join(f"  - {item}" for item in bad[:12])
        raise RuntimeError(
            "Mouse, ROI, or day metadata could not be inferred for every result folder.\n"
            f"Fill the missing cells in {template} and rerun with --metadata.\n"
            f"Incomplete folders:\n{preview}"
        )

    data = data.copy()
    data["mouse_id"] = data["mouse_id"].map(clean_token)
    data["roi_id"] = data["roi_id"].map(clean_token)
    data["reference_day"] = pd.to_numeric(data["reference_day"]).astype(int)
    data["target_day"] = pd.to_numeric(data["target_day"]).astype(int)
    data["include"] = data["include"].map(normalize_bool)
    data["exclusion_reason"] = data["exclusion_reason"].fillna("").astype(str)
    data["roi_uid"] = data["mouse_id"] + ":" + data["roi_id"]
    data["comparison"] = (
        "D" + data["reference_day"].astype(str) + ARROW + "D" + data["target_day"].astype(str)
    )
    data["elapsed_days"] = data["target_day"] - data["reference_day"]
    if (data["elapsed_days"] <= 0).any():
        invalid = data.loc[data["elapsed_days"] <= 0, "relative_result_dir"].tolist()
        raise ValueError(f"Target day must follow reference day. Invalid folders: {invalid}")
    duplicate = data.duplicated(["mouse_id", "roi_id", "reference_day", "target_day"], keep=False)
    if duplicate.any():
        cols = ["mouse_id", "roi_id", "comparison", "relative_result_dir"]
        raise ValueError(
            "Duplicate mouse, ROI, and comparison records were found:\n"
            + data.loc[duplicate, cols].to_string(index=False)
        )
    return data


def family_frame(data: pd.DataFrame, family: str, baseline_day: int) -> pd.DataFrame:
    included = data[data["include"]].copy()
    if family == "cumulative":
        included = included[included["reference_day"] == baseline_day]
    elif family == "consecutive":
        included = included[included["target_day"] - included["reference_day"] == 1]
    else:
        raise ValueError(f"Unknown family: {family}")
    included["family"] = family
    return included.sort_values(["target_day", "reference_day", "mouse_id", "roi_id"])


def comparison_order(data: pd.DataFrame) -> list[str]:
    if data.empty:
        return []
    order = (
        data[["comparison", "reference_day", "target_day"]]
        .drop_duplicates()
        .sort_values(["target_day", "reference_day"])
    )
    return order["comparison"].tolist()


def aggregate_mouse(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data.copy()
    numeric = [
        column
        for column in ROI_METRICS
        + [
            "dice_before",
            "dice_after_rigid",
            "dice_after",
            "displacement_burden_above_threshold",
        ]
        if column in data.columns
    ]
    group_columns = [
        "family",
        "comparison",
        "reference_day",
        "target_day",
        "elapsed_days",
        "mouse_id",
    ]
    grouped = data.groupby(group_columns, dropna=False)[numeric].median().reset_index()
    roi_counts = (
        data.groupby(group_columns, dropna=False)["roi_uid"]
        .nunique()
        .rename("n_rois")
        .reset_index()
    )
    return grouped.merge(roi_counts, on=group_columns, how="left")


def describe_mouse_metric(
    data: pd.DataFrame, family: str, metric: str, label: str
) -> pd.DataFrame:
    rows = []
    subset = data[data["family"] == family]
    for comparison in comparison_order(subset):
        values = subset.loc[subset["comparison"] == comparison, metric].dropna().to_numpy(float)
        rows.append(
            {
                "family": family,
                "comparison": comparison,
                "outcome": label,
                "n_mice": int(values.size),
                "median": percentile(values, 50),
                "q25": percentile(values, 25),
                "q75": percentile(values, 75),
                "minimum": float(np.min(values)) if values.size else np.nan,
                "maximum": float(np.max(values)) if values.size else np.nan,
            }
        )
    return pd.DataFrame(rows)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if valid.size == 0:
        return adjusted.tolist()
    order = valid[np.argsort(values[valid])]
    running = 0.0
    m = len(order)
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def complete_mouse_matrix(
    data: pd.DataFrame, metric: str, order: Sequence[str]
) -> pd.DataFrame:
    matrix = data.pivot_table(index="mouse_id", columns="comparison", values=metric, aggfunc="median")
    present = [label for label in order if label in matrix.columns]
    return matrix.reindex(columns=present).dropna(axis=0, how="any")


def paired_nonparametric_results(
    mouse_data: pd.DataFrame,
    family: str,
    metric: str,
    outcome_label: str,
) -> list[dict]:
    subset = mouse_data[mouse_data["family"] == family]
    order = comparison_order(subset)
    results: list[dict] = []
    matrix = complete_mouse_matrix(subset, metric, order)
    if len(order) >= 3 and matrix.shape[0] >= 3:
        arrays = [matrix[label].to_numpy(float) for label in order]
        statistic, p_value = stats.friedmanchisquare(*arrays)
        results.append(
            {
                "analysis": family,
                "outcome": outcome_label,
                "test": "Friedman repeated-measures test",
                "contrast": "Overall comparison effect",
                "estimate": float(statistic),
                "ci_low": np.nan,
                "ci_high": np.nan,
                "p_value": float(p_value),
                "p_adjusted": float(p_value),
                "n_mice": int(matrix.shape[0]),
                "interpretation_scope": "mouse-level sensitivity analysis",
            }
        )

    pair_rows = []
    for left_index in range(len(order)):
        for right_index in range(left_index + 1, len(order)):
            left = order[left_index]
            right = order[right_index]
            pair = subset[subset["comparison"].isin([left, right])].pivot_table(
                index="mouse_id", columns="comparison", values=metric, aggfunc="median"
            )
            if left not in pair or right not in pair:
                continue
            pair = pair[[left, right]].dropna()
            if len(pair) < 3:
                continue
            difference = pair[right] - pair[left]
            try:
                test = stats.wilcoxon(
                    pair[right], pair[left], alternative="two-sided", method="auto"
                )
                statistic = float(test.statistic)
                p_value = float(test.pvalue)
            except ValueError:
                statistic, p_value = 0.0, 1.0
            pair_rows.append(
                {
                    "analysis": family,
                    "outcome": outcome_label,
                    "test": "Paired Wilcoxon signed-rank test",
                    "contrast": f"{right} minus {left}",
                    "estimate": float(np.median(difference)),
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "p_value": p_value,
                    "p_adjusted": np.nan,
                    "n_mice": int(len(pair)),
                    "test_statistic": statistic,
                    "interpretation_scope": "mouse-level sensitivity analysis",
                }
            )
    adjusted = holm_adjust([row["p_value"] for row in pair_rows])
    for row, adjusted_p in zip(pair_rows, adjusted):
        row["p_adjusted"] = adjusted_p
    results.extend(pair_rows)
    return results


KENWARD_ROGER_R_SCRIPT = r'''
args <- commandArgs(trailingOnly = TRUE)
input_csv <- args[1]
output_csv <- args[2]
summary_txt <- args[3]
diagnostics_csv <- args[4]

required <- c("lme4", "lmerTest", "pbkrtest", "emmeans")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) {
  stop(paste0(
    "Missing R packages: ", paste(missing, collapse = ", "),
    ". Install once with: install.packages(c(\"lme4\", \"lmerTest\", \"pbkrtest\", \"emmeans\"))"
  ))
}

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(pbkrtest)
  library(emmeans)
})

d <- read.csv(input_csv, stringsAsFactors = FALSE, fileEncoding = "UTF-8", check.names = FALSE)
d$mouse_id <- factor(d$mouse_id)
d$roi_uid <- factor(d$roi_uid)
d$comparison <- factor(d$comparison, levels = unique(d$comparison), ordered = FALSE)

fit <- lmerTest::lmer(
  model_outcome ~ comparison + (1 | mouse_id) + (1 | roi_uid),
  data = d,
  REML = TRUE,
  control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 200000))
)

anova_result <- stats::anova(fit, ddf = "Kenward-Roger", type = 3)
comparison_row <- anova_result[grep("^comparison$", rownames(anova_result)), , drop = FALSE]
if (nrow(comparison_row) != 1) stop("The overall comparison effect was not estimable.")

singular_fit <- lme4::isSingular(fit, tol = 1e-4)
convergence_messages <- fit@optinfo$conv$lme4$messages
convergence_text <- if (is.null(convergence_messages)) "" else paste(convergence_messages, collapse = " | ")

overall <- data.frame(
  kind = "overall",
  contrast = "Overall comparison effect",
  estimate_model = NA_real_,
  standard_error = NA_real_,
  ci_low_model = NA_real_,
  ci_high_model = NA_real_,
  statistic = as.numeric(comparison_row[["F value"]]),
  numerator_df = as.numeric(comparison_row[["NumDF"]]),
  denominator_df = as.numeric(comparison_row[["DenDF"]]),
  p_value = as.numeric(comparison_row[["Pr(>F)"]]),
  p_adjusted = as.numeric(comparison_row[["Pr(>F)"]]),
  singular = singular_fit,
  convergence_message = convergence_text,
  stringsAsFactors = FALSE
)

emm <- emmeans::emmeans(fit, ~ comparison, lmer.df = "kenward-roger")
pair_object <- emmeans::contrast(emm, method = "revpairwise", adjust = "none")
pair_summary <- as.data.frame(summary(pair_object, infer = c(TRUE, TRUE), adjust = "none"))

if (nrow(pair_summary) > 0) {
  pair_rows <- data.frame(
    kind = "pairwise",
    contrast = as.character(pair_summary$contrast),
    estimate_model = as.numeric(pair_summary$estimate),
    standard_error = as.numeric(pair_summary$SE),
    ci_low_model = as.numeric(pair_summary$lower.CL),
    ci_high_model = as.numeric(pair_summary$upper.CL),
    statistic = as.numeric(pair_summary$t.ratio),
    numerator_df = 1,
    denominator_df = as.numeric(pair_summary$df),
    p_value = as.numeric(pair_summary$p.value),
    p_adjusted = p.adjust(as.numeric(pair_summary$p.value), method = "holm"),
    singular = singular_fit,
    convergence_message = convergence_text,
    stringsAsFactors = FALSE
  )
  result <- rbind(overall, pair_rows)
} else {
  result <- overall
}

write.csv(result, output_csv, row.names = FALSE, fileEncoding = "UTF-8")

residual_values <- as.numeric(residuals(fit))
fitted_values <- as.numeric(fitted(fit))
residual_sd <- stats::sd(residual_values)
if (is.finite(residual_sd) && residual_sd > 0) {
  standardized_residuals <- (residual_values - mean(residual_values)) / residual_sd
} else {
  standardized_residuals <- rep(NA_real_, length(residual_values))
}
if (length(residual_values) >= 3 && length(residual_values) <= 5000 &&
    is.finite(residual_sd) && residual_sd > 0) {
  shapiro_result <- stats::shapiro.test(residual_values)
  shapiro_w <- as.numeric(shapiro_result$statistic)
  shapiro_p <- as.numeric(shapiro_result$p.value)
} else {
  shapiro_w <- NA_real_
  shapiro_p <- NA_real_
}
diagnostics <- data.frame(
  observation = seq_along(residual_values),
  fitted_value = fitted_values,
  residual = residual_values,
  standardized_residual = standardized_residuals,
  shapiro_w = rep(shapiro_w, length(residual_values)),
  shapiro_p = rep(shapiro_p, length(residual_values))
)
write.csv(diagnostics, diagnostics_csv, row.names = FALSE, fileEncoding = "UTF-8")

summary_lines <- c(
  "Primary nested linear mixed model",
  "Inference: Kenward-Roger F and t tests",
  "Formula: model_outcome ~ comparison + (1 | mouse_id) + (1 | roi_uid)",
  paste0("Singular fit: ", singular_fit),
  paste0("Convergence message: ", ifelse(nchar(convergence_text) == 0, "none", convergence_text)),
  paste0("Residual Shapiro-Wilk W: ", shapiro_w),
  paste0("Residual Shapiro-Wilk p: ", shapiro_p),
  "",
  capture.output(summary(fit, ddf = "Kenward-Roger")),
  "",
  capture.output(anova_result),
  "",
  capture.output(pair_summary)
)
writeLines(summary_lines, summary_txt, useBytes = TRUE)
'''


def resolve_rscript(requested: Path | None) -> Path:
    if requested is not None:
        candidate = requested.expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"Rscript was not found at: {candidate}")
        return candidate
    on_path = shutil.which("Rscript") or shutil.which("Rscript.exe")
    if on_path:
        return Path(on_path).resolve()
    if sys.platform.startswith("win"):
        candidates = sorted(Path("C:/Program Files/R").glob("R-*/bin/Rscript.exe"))
        if candidates:
            return candidates[-1]
    raise RuntimeError(
        "Rscript is required for the primary Kenward-Roger mixed models. Install R, then run "
        "install.packages(c('lme4', 'lmerTest', 'pbkrtest', 'emmeans')) in R. "
        "Use --rscript if Rscript is not on PATH."
    )


def fit_nested_mixed_model(
    roi_data: pd.DataFrame,
    family: str,
    metric: str,
    name: str,
    outcome_label: str,
    transform: str,
    rscript: Path,
) -> ModelResult:
    subset = roi_data[roi_data["family"] == family].copy()
    subset[metric] = pd.to_numeric(subset[metric], errors="coerce")
    subset = subset[np.isfinite(subset[metric])]
    if transform == "log":
        subset = subset[subset[metric] > 0]
        subset["model_outcome"] = np.log(subset[metric].astype(float))
        formula_outcome = f"log({metric})"
    elif transform == "identity":
        subset["model_outcome"] = subset[metric].astype(float)
        formula_outcome = metric
    else:
        raise ValueError(f"Unknown mixed-model transform: {transform}")

    formula = f"{formula_outcome} ~ comparison + (1|mouse) + (1|mouse:ROI)"
    if subset["mouse_id"].nunique() < 4 or subset["comparison"].nunique() < 2:
        return ModelResult(
            name=name,
            success=False,
            formula=formula,
            analysis_family=family,
            outcome_label=outcome_label,
            message="Too few mice or comparison levels for a mixed model.",
        )

    order = comparison_order(subset)
    subset["comparison"] = pd.Categorical(subset["comparison"], categories=order, ordered=True)
    subset = subset.sort_values(["comparison", "mouse_id", "roi_uid"])
    r_input = subset[["model_outcome", "comparison", "mouse_id", "roi_uid"]].copy()
    r_input["comparison"] = r_input["comparison"].astype("string")

    try:
        with tempfile.TemporaryDirectory(prefix="longitudinal_lmm_") as temp_name:
            temp_dir = Path(temp_name)
            input_csv = temp_dir / "model_input.csv"
            output_csv = temp_dir / "model_results.csv"
            summary_path = temp_dir / "model_summary.txt"
            diagnostics_path = temp_dir / "model_diagnostics.csv"
            script_path = temp_dir / "kenward_roger_model.R"
            r_input.to_csv(input_csv, index=False, encoding="utf-8")
            script_path.write_text(KENWARD_ROGER_R_SCRIPT, encoding="utf-8")
            completed = subprocess.run(
                [
                    str(rscript),
                    str(script_path),
                    str(input_csv),
                    str(output_csv),
                    str(summary_path),
                    str(diagnostics_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
                check=False,
            )
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout).strip()
                raise RuntimeError(detail or f"Rscript exited with code {completed.returncode}")
            r_results = pd.read_csv(output_csv)
            diagnostics = pd.read_csv(diagnostics_path)
            summary_text = summary_path.read_text(encoding="utf-8", errors="replace")

        overall = r_results[r_results["kind"] == "overall"]
        if len(overall) != 1:
            raise RuntimeError("The Kenward-Roger overall test was not returned exactly once.")
        overall_row = overall.iloc[0]
        singular = bool(overall_row.get("singular", False))
        convergence_message = str(overall_row.get("convergence_message", "")).strip()
        if convergence_message.lower() == "nan":
            convergence_message = ""
        message_parts = []
        if singular:
            message_parts.append(
                "The random-effects fit was singular; one variance component was estimated near zero."
            )
        if convergence_message:
            message_parts.append(f"R convergence message: {convergence_message}")

        contrast_rows: list[dict] = []
        for _, row in r_results[r_results["kind"] == "pairwise"].iterrows():
            estimate_model = float(row["estimate_model"])
            ci_low_model = float(row["ci_low_model"])
            ci_high_model = float(row["ci_high_model"])
            if transform == "log":
                estimate = float(np.exp(estimate_model))
                ci_low = float(np.exp(ci_low_model))
                ci_high = float(np.exp(ci_high_model))
                effect_measure = "ratio of geometric means"
            else:
                estimate = estimate_model
                ci_low = ci_low_model
                ci_high = ci_high_model
                effect_measure = (
                    "difference in percentage points"
                    if metric == "net_volume_change_percent"
                    else "difference in µm"
                )
            contrast_rows.append(
                {
                    "analysis": family,
                    "outcome": outcome_label,
                    "test": "Nested LMM pairwise contrast, Kenward-Roger t test",
                    "contrast": str(row["contrast"]),
                    "estimate": estimate,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "p_value": float(row["p_value"]),
                    "p_adjusted": float(row["p_adjusted"]),
                    "numerator_df": float(row["numerator_df"]),
                    "denominator_df": float(row["denominator_df"]),
                    "test_statistic": float(row["statistic"]),
                    "n_mice": int(subset["mouse_id"].nunique()),
                    "n_rois": int(subset["roi_uid"].nunique()),
                    "n_observations": int(len(subset)),
                    "effect_measure": effect_measure,
                    "interpretation_scope": "primary ROI-level nested mixed model",
                }
            )

        return ModelResult(
            name=name,
            success=True,
            formula=formula,
            analysis_family=family,
            overall_p=float(overall_row["p_value"]),
            overall_statistic=float(overall_row["statistic"]),
            overall_df=float(overall_row["numerator_df"]),
            denominator_df=float(overall_row["denominator_df"]),
            inference_method="Kenward-Roger small-sample F test",
            outcome_label=outcome_label,
            summary_text=summary_text,
            message=" ".join(message_parts),
            contrast_rows=contrast_rows,
            residuals=diagnostics["residual"].astype(float).tolist(),
            fitted_values=diagnostics["fitted_value"].astype(float).tolist(),
            standardized_residuals=diagnostics["standardized_residual"].astype(float).tolist(),
            shapiro_w=float(diagnostics["shapiro_w"].iloc[0]),
            shapiro_p=float(diagnostics["shapiro_p"].iloc[0]),
        )
    except Exception as exc:
        return ModelResult(
            name=name,
            success=False,
            formula=formula,
            analysis_family=family,
            inference_method="Kenward-Roger small-sample F test",
            outcome_label=outcome_label,
            message=f"Mixed model failed: {exc}",
        )


def axis_anisotropy_results(mouse_data: pd.DataFrame) -> list[dict]:
    cumulative = mouse_data[mouse_data["family"] == "cumulative"]
    if cumulative.empty:
        return []
    terminal_day = cumulative["target_day"].max()
    terminal = cumulative[cumulative["target_day"] == terminal_day].set_index("mouse_id")
    columns = ["median_abs_dx_um", "median_abs_dy_um", "median_abs_dz_um"]
    terminal = terminal.dropna(subset=columns)
    if len(terminal) < 3:
        return []
    statistic, p_value = stats.friedmanchisquare(*(terminal[column] for column in columns))
    results = [
        {
            "analysis": "axis_anisotropy",
            "outcome": "Median absolute displacement component",
            "test": "Friedman repeated-measures test",
            "contrast": f"X versus Y versus Z at D1{ARROW}D{terminal_day}",
            "estimate": float(statistic),
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p_value": float(p_value),
            "p_adjusted": float(p_value),
            "n_mice": int(len(terminal)),
            "interpretation_scope": "exploratory mouse-level axis analysis",
        }
    ]
    labels = ["X", "Y", "Z"]
    pair_rows = []
    for i in range(3):
        for j in range(i + 1, 3):
            left, right = columns[i], columns[j]
            difference = terminal[right] - terminal[left]
            try:
                test = stats.wilcoxon(terminal[right], terminal[left], method="auto")
                p = float(test.pvalue)
                statistic_value = float(test.statistic)
            except ValueError:
                p, statistic_value = 1.0, 0.0
            pair_rows.append(
                {
                    "analysis": "axis_anisotropy",
                    "outcome": "Median absolute displacement component",
                    "test": "Paired Wilcoxon signed-rank test",
                    "contrast": f"{labels[j]} minus {labels[i]}",
                    "estimate": float(np.median(difference)),
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "p_value": p,
                    "p_adjusted": np.nan,
                    "n_mice": int(len(terminal)),
                    "test_statistic": statistic_value,
                    "interpretation_scope": "exploratory mouse-level axis analysis",
                }
            )
    for row, adjusted in zip(pair_rows, holm_adjust([row["p_value"] for row in pair_rows])):
        row["p_adjusted"] = adjusted
    return results + pair_rows


def save_figure(fig: plt.Figure, path_without_suffix: Path, dpi: int) -> None:
    fig.savefig(path_without_suffix.with_suffix(".png"), dpi=dpi)
    fig.savefig(path_without_suffix.with_suffix(".tif"), dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def significance_label(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "not estimable"
    if p_value < 0.0001:
        return "****"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def find_test_p(
    stats_table: pd.DataFrame, family: str, outcome: str, test_name: str
) -> float:
    rows = stats_table[
        (stats_table["analysis"] == family)
        & (stats_table["outcome"] == outcome)
        & (stats_table["test"] == test_name)
    ]
    return float(rows.iloc[0]["p_value"]) if not rows.empty else np.nan


def annotate_test(
    ax: plt.Axes,
    stats_table: pd.DataFrame,
    family: str,
    outcome: str,
    test_name: str,
    display_name: str,
) -> None:
    p_value = find_test_p(stats_table, family, outcome, test_name)
    label = significance_label(p_value)
    p_text = f"p = {format_p(p_value)}" if np.isfinite(p_value) else "p not estimable"
    ax.text(
        0.98,
        0.98,
        f"{display_name}: {label}\n{p_text}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=COLORS["navy"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": COLORS["light_gray"]},
    )


def annotate_primary_mixed_model(
    ax: plt.Axes, stats_table: pd.DataFrame, family: str, outcome: str
) -> None:
    annotate_test(
        ax,
        stats_table,
        family,
        outcome,
        "Nested LMM, Kenward-Roger F test",
        "Mixed model",
    )


def annotate_friedman(
    ax: plt.Axes, stats_table: pd.DataFrame, family: str, outcome: str
) -> None:
    annotate_test(
        ax,
        stats_table,
        family,
        outcome,
        "Friedman repeated-measures test",
        "Friedman",
    )


def summary_legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [0], [0], marker="o", linestyle="none", markerfacecolor="none",
            markeredgecolor=COLORS["gray"], markersize=5, label="ROI value",
        ),
        Line2D(
            [0], [0], marker="o", linestyle="-", color=COLORS["gray"],
            markerfacecolor=COLORS["gray"], markersize=5, linewidth=1, label="Mouse median",
        ),
        Line2D(
            [0], [0], marker="D", linestyle="-", color=COLORS["navy"],
            markerfacecolor=COLORS["navy"], markersize=6, linewidth=3, label="Group median and IQR",
        ),
    ]


def draw_distribution_trajectory(
    ax: plt.Axes,
    roi_data: pd.DataFrame,
    mouse_data: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    zero_line: bool = False,
) -> None:
    order = comparison_order(mouse_data)
    x_positions = np.arange(len(order), dtype=float)
    mouse_ids = sorted(mouse_data["mouse_id"].unique())
    cmap = plt.get_cmap("tab10")
    for mouse_index, mouse_id in enumerate(mouse_ids):
        color = cmap(mouse_index % 10)
        subject = mouse_data[mouse_data["mouse_id"] == mouse_id].set_index("comparison")
        xs, ys = [], []
        for x, comparison in zip(x_positions, order):
            if comparison in subject.index:
                value = subject.loc[comparison, metric]
                if isinstance(value, pd.Series):
                    value = value.iloc[0]
                if np.isfinite(value):
                    xs.append(x)
                    ys.append(float(value))
            roi_values = roi_data.loc[
                (roi_data["mouse_id"] == mouse_id) & (roi_data["comparison"] == comparison), metric
            ].dropna()
            if len(roi_values):
                jitter = np.linspace(-0.05, 0.05, len(roi_values))
                ax.scatter(
                    x + jitter,
                    roi_values,
                    s=14,
                    facecolors="none",
                    edgecolors=[color],
                    linewidths=0.7,
                    alpha=0.55,
                    zorder=2,
                )
        if xs:
            ax.plot(xs, ys, color=color, alpha=0.50, linewidth=0.9, zorder=1)
            ax.scatter(xs, ys, color=[color], s=25, edgecolors="white", linewidths=0.5, zorder=3)

    for x, comparison in zip(x_positions, order):
        values = mouse_data.loc[mouse_data["comparison"] == comparison, metric].dropna().to_numpy(float)
        if not values.size:
            continue
        q25, med, q75 = np.percentile(values, [25, 50, 75])
        ax.vlines(x, q25, q75, color=COLORS["navy"], linewidth=3.0, zorder=5)
        ax.scatter([x], [med], color=COLORS["navy"], s=54, marker="D", zorder=6)
    ax.set_xticks(x_positions, order)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    if zero_line:
        ax.axhline(0, color=COLORS["gray"], linewidth=1.0, linestyle="--", zorder=0)
    ax.grid(axis="y", color=COLORS["light_gray"], linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def figure_displacement(
    cumulative_roi: pd.DataFrame,
    consecutive_roi: pd.DataFrame,
    cumulative_mouse: pd.DataFrame,
    consecutive_mouse: pd.DataFrame,
    stats_table: pd.DataFrame,
    output_dir: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8))
    draw_distribution_trajectory(
        axes[0],
        cumulative_roi,
        cumulative_mouse,
        "median_displacement_um",
        "Local displacement (µm)",
        "A  Cumulative median displacement",
    )
    annotate_primary_mixed_model(axes[0], stats_table, "cumulative", "Median displacement (µm)")
    draw_distribution_trajectory(
        axes[1],
        consecutive_roi,
        consecutive_mouse,
        "median_displacement_um",
        "Local displacement (µm)",
        "B  Consecutive median displacement",
    )
    annotate_primary_mixed_model(axes[1], stats_table, "consecutive", "Median displacement (µm)")
    draw_distribution_trajectory(
        axes[2],
        cumulative_roi,
        cumulative_mouse,
        "net_volume_change_percent",
        "Net supported-region volume change (%)",
        "C  Cumulative net volume change",
        zero_line=True,
    )
    annotate_primary_mixed_model(axes[2], stats_table, "cumulative", "Net volume change (%)")
    fig.legend(
        handles=summary_legend_handles(), loc="lower center", ncol=3,
        frameon=False, bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle(
        "Exploratory longitudinal deformation",
        fontsize=14,
        fontweight="bold",
        color=COLORS["navy"],
        y=0.97,
    )
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.20, top=0.82, wspace=0.30)
    save_figure(fig, output_dir / "figure_01_main_longitudinal_results", dpi)


def figure_mixed_model_diagnostics(
    mixed_models: Sequence[ModelResult], output_dir: Path, dpi: int
) -> None:
    titles = {
        "cumulative_displacement": "A  Cumulative displacement",
        "consecutive_displacement": "B  Consecutive displacement",
        "cumulative_volume": "C  Net volume change",
    }
    ylabels = {
        "cumulative_displacement": "Model residual (µm)",
        "consecutive_displacement": "Model residual (µm)",
        "cumulative_volume": "Model residual (percentage points)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    for ax, model in zip(axes, mixed_models):
        residuals = np.asarray(model.residuals, dtype=float)
        residuals = residuals[np.isfinite(residuals)]
        ax.set_title(titles.get(model.name, model.name), loc="left", fontweight="bold")
        ax.set_xlabel("Theoretical normal quantile")
        ax.set_ylabel(ylabels.get(model.name, "Model residual"))
        ax.grid(color=COLORS["light_gray"], linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        if residuals.size < 3:
            ax.text(0.5, 0.5, "Not estimable", ha="center", va="center", transform=ax.transAxes)
            continue
        theoretical, ordered = stats.probplot(residuals, dist="norm", fit=False)
        fit = stats.linregress(theoretical, ordered)
        theoretical = np.asarray(theoretical, dtype=float)
        ordered = np.asarray(ordered, dtype=float)
        ax.plot(
            theoretical,
            fit.intercept + fit.slope * theoretical,
            color=COLORS["navy"],
            linewidth=1.5,
            zorder=1,
        )
        ax.scatter(
            theoretical,
            ordered,
            color=COLORS["teal"],
            edgecolors="white",
            linewidths=0.5,
            s=30,
            zorder=2,
        )
        shapiro_text = (
            f"Shapiro-Wilk p = {format_p(model.shapiro_p)}"
            if np.isfinite(model.shapiro_p)
            else "Shapiro-Wilk not estimable"
        )
        ax.text(
            0.04,
            0.96,
            shapiro_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            color=COLORS["navy"],
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": COLORS["light_gray"],
            },
        )
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["teal"],
                   markeredgecolor="white", label="Ordered residuals"),
            Line2D([0], [0], color=COLORS["navy"], linewidth=1.5, label="Normal reference line"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle(
        "Mixed-model residual diagnostics",
        fontsize=14,
        fontweight="bold",
        color=COLORS["navy"],
        y=0.97,
    )
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.22, top=0.82, wspace=0.31)
    save_figure(fig, output_dir / "supplementary_figure_03_model_diagnostics", dpi)


def axis_long_frame(mouse_data: pd.DataFrame) -> pd.DataFrame:
    columns = {
        "median_abs_dx_um": "X",
        "median_abs_dy_um": "Y",
        "median_abs_dz_um": "Z",
    }
    long = mouse_data.melt(
        id_vars=["family", "comparison", "reference_day", "target_day", "mouse_id"],
        value_vars=list(columns),
        var_name="axis_metric",
        value_name="median_absolute_component_um",
    )
    long["axis"] = long["axis_metric"].map(columns)
    return long.dropna(subset=["median_absolute_component_um"])


def figure_axis_analysis(
    mouse_data: pd.DataFrame, stats_table: pd.DataFrame, output_dir: Path, dpi: int
) -> None:
    cumulative = mouse_data[mouse_data["family"] == "cumulative"].copy()
    if cumulative.empty:
        return
    terminal_day = cumulative["target_day"].max()
    terminal = cumulative[cumulative["target_day"] == terminal_day]
    absolute_long = axis_long_frame(terminal)
    signed_columns = {
        "median_signed_dx_um": "X",
        "median_signed_dy_um": "Y",
        "median_signed_dz_um": "Z",
    }
    signed_long = terminal.melt(
        id_vars=["mouse_id", "comparison"],
        value_vars=list(signed_columns),
        var_name="axis_metric",
        value_name="signed_component_um",
    )
    signed_long["axis"] = signed_long["axis_metric"].map(signed_columns)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for axis_index, axis in enumerate(("X", "Y", "Z")):
        values = absolute_long[absolute_long["axis"] == axis]
        x = np.full(len(values), axis_index, dtype=float)
        jitter = np.linspace(-0.07, 0.07, max(1, len(values)))[: len(values)]
        axes[0].scatter(
            x + jitter,
            values["median_absolute_component_um"],
            color=AXIS_COLORS[axis],
            s=34,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
        )
        if len(values):
            q25, med, q75 = np.percentile(values["median_absolute_component_um"], [25, 50, 75])
            axes[0].vlines(axis_index, q25, q75, color=COLORS["navy"], linewidth=3)
            axes[0].scatter(axis_index, med, color=COLORS["navy"], marker="D", s=50, zorder=5)

        signed = signed_long[signed_long["axis"] == axis]
        jitter = np.linspace(-0.07, 0.07, max(1, len(signed)))[: len(signed)]
        axes[1].scatter(
            np.full(len(signed), axis_index) + jitter,
            signed["signed_component_um"],
            color=AXIS_COLORS[axis],
            s=34,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
        )
        if len(signed):
            q25, med, q75 = np.percentile(signed["signed_component_um"], [25, 50, 75])
            axes[1].vlines(axis_index, q25, q75, color=COLORS["navy"], linewidth=3)
            axes[1].scatter(axis_index, med, color=COLORS["navy"], marker="D", s=50, zorder=5)

    for ax in axes:
        ax.set_xticks([0, 1, 2], ["X", "Y", "Z"])
        ax.grid(axis="y", color=COLORS["light_gray"], linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("A  Axis contribution", loc="left", fontweight="bold")
    axes[0].set_ylabel("Median absolute component (µm)")
    annotate_friedman(
        axes[0], stats_table, "axis_anisotropy", "Median absolute displacement component"
    )
    axes[1].axhline(0, color=COLORS["gray"], linewidth=1)
    axes[1].set_title("B  Net signed component", loc="left", fontweight="bold")
    axes[1].set_ylabel("Median signed component (µm)")
    fig.suptitle(
        f"Exploratory directionality at D1{ARROW}D{terminal_day}",
        fontsize=14,
        fontweight="bold",
        color=COLORS["navy"],
    )
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="none", color=COLORS["gray"], label="Mouse median"),
            Line2D([0], [0], marker="D", linestyle="-", color=COLORS["navy"], linewidth=3,
                   label="Group median and IQR"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.20, top=0.84, wspace=0.22)
    save_figure(fig, output_dir / "supplementary_figure_01_axis_directionality", dpi)


def figure_jacobian_burden(mouse_data: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)
    for ax, family, title in zip(
        axes,
        ("cumulative", "consecutive"),
        ("A  Cumulative comparisons", "B  Consecutive comparisons"),
    ):
        subset = mouse_data[mouse_data["family"] == family]
        order = comparison_order(subset)
        for burden_name, color, marker, offset, label in (
            ("expansion_burden", COLORS["coral"], "o", -0.10, "Expansion"),
            ("compression_burden", COLORS["teal"], "s", 0.10, "Compression"),
        ):
            medians = []
            q25s = []
            q75s = []
            for index, comparison in enumerate(order):
                values = subset.loc[subset["comparison"] == comparison, burden_name].dropna() * 100
                jitter = np.linspace(-0.035, 0.035, max(1, len(values)))[: len(values)]
                ax.scatter(
                    index + offset + jitter,
                    values,
                    color=color,
                    alpha=0.55,
                    s=20,
                    marker=marker,
                    edgecolors="white",
                    linewidths=0.4,
                )
                if len(values):
                    q25, med, q75 = np.percentile(values, [25, 50, 75])
                else:
                    q25 = med = q75 = np.nan
                q25s.append(q25)
                medians.append(med)
                q75s.append(q75)
            xs = np.arange(len(order)) + offset
            ax.errorbar(
                xs,
                medians,
                yerr=[np.asarray(medians) - np.asarray(q25s), np.asarray(q75s) - np.asarray(medians)],
                color=color,
                marker=marker,
                linewidth=1.5,
                capsize=3,
                label=label,
            )
        ax.set_xticks(np.arange(len(order)), order)
        ax.set_ylabel("Burden (% of supported voxels)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", color=COLORS["light_gray"], linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle(
        "Local expansion and compression burden",
        fontsize=14,
        fontweight="bold",
        color=COLORS["navy"],
    )
    save_figure(fig, output_dir / "supplementary_figure_02_jacobian_burden", dpi)


def draw_grouped_qc_metric(
    ax: plt.Axes,
    data: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    scale: float = 1.0,
) -> None:
    order = comparison_order(data)
    for index, comparison in enumerate(order):
        values = data.loc[data["comparison"] == comparison, metric].dropna().to_numpy(float) * scale
        if not values.size:
            continue
        jitter = np.linspace(-0.12, 0.12, len(values))
        ax.scatter(
            index + jitter,
            values,
            s=20,
            color=COLORS["teal"],
            alpha=0.42,
            edgecolors="white",
            linewidths=0.4,
            zorder=2,
        )
        q25, med, q75 = np.percentile(values, [25, 50, 75])
        ax.vlines(index, q25, q75, color=COLORS["navy"], linewidth=3, zorder=4)
        ax.scatter(index, med, color=COLORS["navy"], marker="D", s=48, zorder=5)
    ax.set_xticks(np.arange(len(order)), order)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", color=COLORS["light_gray"], linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def figure_qc(roi_data: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    data = roi_data[roi_data["include"]].copy()
    if data.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))

    stages = ["Before", "After rigid", "After combined"]
    stage_columns = ["dice_before", "dice_after_rigid", "dice_after"]
    stage_x = np.arange(len(stages))
    for _, row in data.iterrows():
        values = pd.to_numeric(row[stage_columns], errors="coerce").to_numpy(float)
        if np.isfinite(values).any():
            axes[0, 0].plot(stage_x, values, color=COLORS["gray"], alpha=0.18, linewidth=0.8)
    for index, column in enumerate(stage_columns):
        values = data[column].dropna().to_numpy(float)
        if values.size:
            q25, med, q75 = np.percentile(values, [25, 50, 75])
            axes[0, 0].vlines(index, q25, q75, color=COLORS["navy"], linewidth=3, zorder=4)
            axes[0, 0].scatter(index, med, color=COLORS["navy"], marker="D", s=52, zorder=5)
    axes[0, 0].set_xticks(stage_x, stages)
    axes[0, 0].set_ylabel("Dice coefficient")
    axes[0, 0].set_title("A  Overlap across registration stages", loc="left", fontweight="bold")
    axes[0, 0].grid(axis="y", color=COLORS["light_gray"], linewidth=0.6)
    axes[0, 0].spines[["top", "right"]].set_visible(False)

    draw_grouped_qc_metric(
        axes[0, 1], data, "dice_after", "Final Dice coefficient", "B  Final overlap by comparison"
    )
    draw_grouped_qc_metric(
        axes[1, 0], data, "nonpositive_jacobian_fraction", "Non-positive J (%)",
        "C  Jacobian folding by comparison", scale=100.0,
    )
    folding_max = 100.0 * data["nonpositive_jacobian_fraction"].fillna(0).max()
    axes[1, 0].set_ylim(-0.002, max(0.05, float(folding_max) * 1.15))
    draw_grouped_qc_metric(
        axes[1, 1], data, "p95_displacement_um", "95th percentile displacement (µm)",
        "D  Upper-tail displacement by comparison",
    )

    fig.legend(
        handles=[
            Line2D([0], [0], color=COLORS["gray"], linewidth=1, label="Registration trajectory"),
            Line2D([0], [0], marker="o", linestyle="none", color=COLORS["teal"],
                   alpha=0.6, label="ROI comparison"),
            Line2D([0], [0], marker="D", linestyle="-", color=COLORS["navy"], linewidth=3,
                   label="Median and IQR"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.012),
    )
    fig.suptitle(
        "Registration quality control",
        fontsize=14,
        fontweight="bold",
        color=COLORS["navy"],
        y=0.975,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.14, top=0.88, wspace=0.20, hspace=0.28)
    save_figure(fig, output_dir / "figure_02_registration_qc", dpi)


def format_number(value: object, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(number):
        return "NA"
    return f"{number:.{digits}f}"


def format_p(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(number):
        return "NA"
    if number < 0.001:
        return "<0.001"
    return f"{number:.3f}"


def p_phrase(p_value: float, alpha: float = 0.05) -> str:
    if not np.isfinite(p_value):
        return "was not estimable"
    if p_value < alpha:
        return "showed evidence of differences"
    return "did not show clear evidence of differences"


def html_table(frame: pd.DataFrame, digits: int = 3) -> str:
    if frame.empty:
        return "<p>No estimable results.</p>"
    shown = frame.copy()
    for column in shown.select_dtypes(include=[np.number]).columns:
        if column in {"p_value", "p_adjusted"}:
            shown[column] = shown[column].map(format_p)
        else:
            shown[column] = shown[column].map(lambda value: format_number(value, digits))
    return shown.to_html(index=False, border=0, classes="data-table", escape=True)


def describe_sentence(descriptive: pd.DataFrame, comparison: str) -> str:
    row = descriptive[descriptive["comparison"] == comparison]
    if row.empty:
        return f"{comparison}: not estimable."
    item = row.iloc[0]
    return (
        f"{comparison}: median {format_number(item['median'])} µm, "
        f"IQR {format_number(item['q25'])} to {format_number(item['q75'])} µm, "
        f"n = {int(item['n_mice'])} mice."
    )


def build_interpretations(
    cumulative_desc: pd.DataFrame,
    consecutive_desc: pd.DataFrame,
    volume_desc: pd.DataFrame,
    stats_table: pd.DataFrame,
    mixed_models: Sequence[ModelResult],
    mouse_data: pd.DataFrame,
    expansion_threshold: float,
    compression_threshold: float,
) -> dict[str, str]:
    cumulative_order = cumulative_desc["comparison"].tolist()
    consecutive_order = consecutive_desc["comparison"].tolist()

    cumulative_model = next(
        (item for item in mixed_models if item.name == "cumulative_displacement"), None
    )
    consecutive_model = next(
        (item for item in mixed_models if item.name == "consecutive_displacement"), None
    )
    volume_model = next((item for item in mixed_models if item.name == "cumulative_volume"), None)
    cumulative_sensitivity_p = find_test_p(
        stats_table,
        "cumulative",
        "Median displacement (µm)",
        "Friedman repeated-measures test",
    )
    consecutive_sensitivity_p = find_test_p(
        stats_table,
        "consecutive",
        "Median displacement (µm)",
        "Friedman repeated-measures test",
    )
    volume_sensitivity_p = find_test_p(
        stats_table,
        "cumulative",
        "Net volume change (%)",
        "Friedman repeated-measures test",
    )

    cumulative_text = " ".join(describe_sentence(cumulative_desc, item) for item in cumulative_order)
    if cumulative_model and cumulative_model.success:
        cumulative_text += (
            f" The primary nested linear mixed model {p_phrase(cumulative_model.overall_p)} "
            f"across cumulative comparisons, Kenward-Roger F({format_number(cumulative_model.overall_df, 1)}, "
            f"{format_number(cumulative_model.denominator_df, 1)}) = "
            f"{format_number(cumulative_model.overall_statistic)}, "
            f"p {('=' if cumulative_model.overall_p >= 0.001 else '')}"
            f"{format_p(cumulative_model.overall_p)}."
        )
    cumulative_text += (
        f" The mouse-level Friedman sensitivity analysis "
        f"{p_phrase(cumulative_sensitivity_p)} "
        f"(p {('=' if cumulative_sensitivity_p >= 0.001 else '')}"
        f"{format_p(cumulative_sensitivity_p)})."
    )
    cumulative_text += (
        " This analysis estimates accumulation relative to D1. It does not test displacement "
        "against zero. A repeated-acquisition control or independently validated noise threshold "
        "is needed to separate biological change from measurement error."
    )

    consecutive_text = " ".join(describe_sentence(consecutive_desc, item) for item in consecutive_order)
    if consecutive_model and consecutive_model.success:
        consecutive_text += (
            f" The primary nested linear mixed model {p_phrase(consecutive_model.overall_p)} "
            f"across consecutive intervals, Kenward-Roger F({format_number(consecutive_model.overall_df, 1)}, "
            f"{format_number(consecutive_model.denominator_df, 1)}) = "
            f"{format_number(consecutive_model.overall_statistic)}, "
            f"p {('=' if consecutive_model.overall_p >= 0.001 else '')}"
            f"{format_p(consecutive_model.overall_p)}."
        )
    consecutive_text += (
        f" The mouse-level Friedman sensitivity analysis "
        f"{p_phrase(consecutive_sensitivity_p)} "
        f"(p {('=' if consecutive_sensitivity_p >= 0.001 else '')}"
        f"{format_p(consecutive_sensitivity_p)})."
    )
    consecutive_text += (
        " A non-significant result does not demonstrate equal pace. Equivalence requires a "
        "predefined biologically acceptable difference and adequate precision."
    )

    volume_sentences = []
    for comparison in volume_desc["comparison"].tolist():
        row = volume_desc[volume_desc["comparison"] == comparison].iloc[0]
        volume_sentences.append(
            f"{comparison}: median {format_number(row['median'])}%, IQR "
            f"{format_number(row['q25'])}% to {format_number(row['q75'])}%, "
            f"n = {int(row['n_mice'])} mice."
        )
    volume_text = " ".join(volume_sentences)
    volume_text += " Net supported-region volume change was calculated as 100 × (mean Jacobian − 1)."
    if volume_model and volume_model.success:
        volume_text += (
            f" The primary nested linear mixed model {p_phrase(volume_model.overall_p)} across "
            f"cumulative comparisons, Kenward-Roger F({format_number(volume_model.overall_df, 1)}, "
            f"{format_number(volume_model.denominator_df, 1)}) = "
            f"{format_number(volume_model.overall_statistic)}, "
            f"p {('=' if volume_model.overall_p >= 0.001 else '')}{format_p(volume_model.overall_p)}."
        )
    volume_text += (
        f" The mouse-level Friedman sensitivity analysis {p_phrase(volume_sensitivity_p)} "
        f"(p {('=' if volume_sensitivity_p >= 0.001 else '')}{format_p(volume_sensitivity_p)}). "
        "Mean Jacobian is used "
        "because it represents the integrated volume ratio over the supported region; median "
        "Jacobian represents only the typical voxel. A non-significant test and values near zero "
        "support the descriptive statement that no clear net volume change was detected, but do "
        "not prove volume equivalence or absence of local expansion and compression."
    )

    axis_rows = stats_table[
        (stats_table["analysis"] == "axis_anisotropy")
        & (stats_table["contrast"].str.contains("X versus", na=False))
    ]
    cumulative = mouse_data[mouse_data["family"] == "cumulative"]
    if not cumulative.empty:
        terminal = cumulative[cumulative["target_day"] == cumulative["target_day"].max()]
        axis_medians = {
            axis: terminal[column].median()
            for axis, column in (
                ("X", "median_abs_dx_um"),
                ("Y", "median_abs_dy_um"),
                ("Z", "median_abs_dz_um"),
            )
        }
        dominant = max(axis_medians, key=lambda key: -np.inf if pd.isna(axis_medians[key]) else axis_medians[key])
        axis_text = (
            f"The largest median absolute component was {dominant} "
            f"({format_number(axis_medians[dominant])} µm) at the terminal cumulative comparison."
        )
        if not axis_rows.empty:
            p = float(axis_rows.iloc[0]["p_value"])
            axis_text += (
                f" The paired axis comparison {p_phrase(p)}, "
                f"p {('=' if p >= 0.001 else '')}{format_p(p)}."
            )
        axis_text += (
            " Absolute components measure axis dominance. Signed components measure net residual "
            "shift and remain sensitive to coordinate orientation and imperfect rigid correction."
        )
    else:
        axis_text = "Axis directionality was not estimable."

    jacobian_text = (
        f"Expansion burden is the percentage of supported voxels with J > {expansion_threshold:.3f}. "
        f"Compression burden is the percentage with J < {compression_threshold:.3f}. These are "
        "deformation burdens, not direct edema measurements. Median Jacobian alone may hide "
        "coexisting expansion and compression."
    )
    return {
        "cumulative": cumulative_text,
        "consecutive": consecutive_text,
        "volume": volume_text,
        "axis": axis_text,
        "jacobian": jacobian_text,
    }


def write_html_report(
    path: Path,
    roi_data: pd.DataFrame,
    mouse_data: pd.DataFrame,
    descriptive: pd.DataFrame,
    stats_table: pd.DataFrame,
    mixed_models: Sequence[ModelResult],
    interpretations: dict[str, str],
    expansion_threshold: float,
    compression_threshold: float,
    displacement_threshold_um: float | None,
) -> None:
    included = roi_data[roi_data["include"]]
    excluded = roi_data[~roi_data["include"]]
    model_rows = []
    for model in mixed_models:
        model_rows.append(
            {
                "analysis": model.name,
                "success": model.success,
                "formula": model.formula,
                "inference": model.inference_method,
                "F_statistic": model.overall_statistic,
                "numerator_df": model.overall_df,
                "denominator_df": model.denominator_df,
                "p_value": model.overall_p,
                "residual_Shapiro_W": model.shapiro_w,
                "residual_Shapiro_p": model.shapiro_p,
                "message": model.message,
            }
        )
    model_table = pd.DataFrame(model_rows)
    exclusion_table = excluded[
        ["mouse_id", "roi_id", "comparison", "relative_result_dir", "exclusion_reason"]
    ] if not excluded.empty else pd.DataFrame()
    threshold_text = (
        f"{displacement_threshold_um:.3f} µm" if displacement_threshold_um is not None else "not supplied"
    )
    css = """
    body { font-family: Arial, sans-serif; color: #14263D; margin: 32px auto; max-width: 1150px; line-height: 1.5; }
    h1, h2, h3 { color: #14263D; }
    h1 { margin-bottom: 4px; }
    .subtitle { color: #59636E; margin-top: 0; }
    .data-table { border-collapse: collapse; width: 100%; margin: 12px 0 24px; font-size: 13px; }
    .data-table th { background: #14263D; color: white; padding: 7px; text-align: left; }
    .data-table td { border: 1px solid #D9DEE3; padding: 6px; }
    .data-table tr:nth-child(even) { background: #F7F8FA; }
    img { width: 100%; max-width: 1050px; border: 1px solid #D9DEE3; margin: 8px 0 24px; }
    code { background: #F1F3F5; padding: 2px 4px; }
    .scope { color: #59636E; }
    """
    report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Longitudinal deformation analysis</title>
<style>{css}</style></head><body>
<h1>Longitudinal deformation analysis</h1>
<p class="subtitle">Generated by longitudinal_deformation_statistics.py version {VERSION}</p>

<h2>Dataset</h2>
<p>{included['mouse_id'].nunique()} mice, {included['roi_uid'].nunique()} mouse-specific ROIs, and
{len(included)} registered ROI comparisons were included. {len(excluded)} comparisons were excluded.</p>
<p>The voxel was used only to calculate ROI summaries. Mouse was treated as the biological inference unit.
Nested linear mixed models are primary and include random intercepts for mouse and ROI nested within mouse.
Kenward-Roger degrees of freedom provide small-sample correction. Mouse-level non-parametric tests are
sensitivity analyses.</p>
<p>Expansion threshold: J &gt; {expansion_threshold:.3f}. Compression threshold: J &lt; {compression_threshold:.3f}.
Validated displacement threshold: {html.escape(threshold_text)}.</p>

<h2>Main exploratory results</h2>
<h3>Does local displacement accumulate relative to D1?</h3>
<p>{html.escape(interpretations['cumulative'])}</p>
<h3>Does displacement differ among consecutive intervals?</h3>
<p>{html.escape(interpretations['consecutive'])}</p>
<h3>Did the supported region show a net volume change?</h3>
<p>{html.escape(interpretations['volume'])}</p>
<img src="figure_01_main_longitudinal_results.png" alt="Main longitudinal deformation figure">

<h2>Registration quality control</h2>
<p>Panel A shows Dice overlap across registration stages. Panels B to D summarize final overlap,
non-positive Jacobian values, and upper-tail displacement by comparison. These are QC summaries,
not biological hypothesis tests, so significance symbols are intentionally not added.</p>
<img src="figure_02_registration_qc.png" alt="Registration quality-control figure">

<h2>Supplementary exploratory outputs</h2>
<h3>Directionality</h3>
<p>{html.escape(interpretations['axis'])}</p>
<img src="supplementary_figure_01_axis_directionality.png" alt="Axis directionality figure">

<h3>Local Jacobian burden</h3>
<p>{html.escape(interpretations['jacobian'])}</p>
<img src="supplementary_figure_02_jacobian_burden.png" alt="Jacobian burden figure">

<h3>Mixed-model residual diagnostics</h3>
<p>Each Q-Q plot compares the model residuals with the pattern expected under an approximately normal
distribution. Points that remain reasonably close to the reference line support the model assumption.
The Shapiro-Wilk result is shown as a diagnostic, not as an automatic rule for choosing or rejecting a
model. With a small study, the plot, the size of any departures, and influential observations matter more
than the Shapiro-Wilk p-value alone.</p>
<img src="supplementary_figure_03_model_diagnostics.png" alt="Mixed-model residual Q-Q plots">

<h2>How the tests work</h2>
<ol>
<li>Voxel measurements are spatially correlated, so they are summarized within each ROI and are never
treated as independent replicates.</li>
<li>The primary nested linear mixed model uses every ROI summary. Comparison is a categorical fixed effect.
Mouse and ROI nested within mouse are random intercepts.</li>
<li>Displacement is analysed on its original micrometre scale. Pairwise displacement effects are therefore
reported as differences in µm. Net volume change is analysed on its original scale and pairwise effects are
reported as percentage-point differences.</li>
<li>Kenward-Roger correction adjusts the F and t tests for the small number of mice. Pairwise mixed-model
contrasts use Holm correction.</li>
<li>Residual Q-Q plots check whether the remaining model errors are approximately normal. The model does
not require the raw ROI values themselves to be normally distributed.</li>
<li>Figure labels follow: ns p ≥ 0.05, * p &lt; 0.05, ** p &lt; 0.01, *** p &lt; 0.001,
and **** p &lt; 0.0001. Each main panel shows its overall Kenward-Roger mixed-model test.</li>
<li>Mouse-level Friedman tests and Holm-corrected paired Wilcoxon tests repeat the analysis after reducing
each comparison to one median per mouse. They are sensitivity analyses.</li>
</ol>

<h2>Mouse-level descriptive statistics</h2>
{html_table(descriptive)}

<h2>Statistical tests</h2>
<p class="scope">Kenward-Roger nested mixed models are primary. Their pairwise contrasts use Holm correction.
Mouse-level Friedman and Wilcoxon tests are sensitivity analyses.</p>
{html_table(stats_table)}

<h2>Nested mixed models</h2>
{html_table(model_table)}

<h2>Excluded comparisons</h2>
{html_table(exclusion_table)}

<h2>Interpretation limits</h2>
<p>Magnitude should not be tested against zero because registration noise produces positive values.
A same-image identity test assesses algorithmic identity, while repeated image acquisition is needed to
estimate acquisition and repositioning variability. Directional inference requires consistent anatomical
axes across mice. Jacobian burden describes local deformation and does not establish edema without an
independent edema measure.</p>
</body></html>"""
    path.write_text(report, encoding="utf-8")


def main() -> int:
    args = parse_args()
    input_root = (args.input_root or choose_input_folder()).resolve()
    if not input_root.is_dir():
        raise NotADirectoryError(input_root)
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else input_root / "longitudinal_statistical_analysis"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_outputs = [
        path
        for path in output_dir.iterdir()
        if path.name != "metadata_template.csv" and path.is_file()
    ]
    if existing_outputs and not args.overwrite:
        raise FileExistsError(
            f"Analysis output folder is not empty: {output_dir}\n"
            "Use --overwrite or choose another --output-dir."
        )
    if args.expansion_threshold <= 1:
        raise ValueError("--expansion-threshold must be greater than 1")
    if args.compression_threshold >= 1 or args.compression_threshold <= 0:
        raise ValueError("--compression-threshold must lie between 0 and 1")
    if args.displacement_threshold_um is not None and args.displacement_threshold_um < 0:
        raise ValueError("--displacement-threshold-um cannot be negative")

    configure_plot_style()
    data = discover_results(
        input_root,
        output_dir,
        args.expansion_threshold,
        args.compression_threshold,
        args.displacement_threshold_um,
    )
    data = apply_metadata(data, args.metadata)
    data = validate_metadata(data, output_dir)
    data.to_csv(output_dir / "roi_level_analysis_dataset.csv", index=False)

    cumulative_roi = family_frame(data, "cumulative", args.primary_baseline_day)
    consecutive_roi = family_frame(data, "consecutive", args.primary_baseline_day)
    if cumulative_roi.empty:
        raise RuntimeError(
            f"No cumulative comparisons referenced D{args.primary_baseline_day}. Check metadata."
        )
    if consecutive_roi.empty:
        raise RuntimeError("No consecutive day comparisons were found. Check metadata.")
    family_roi = pd.concat([cumulative_roi, consecutive_roi], ignore_index=True)
    mouse_data = aggregate_mouse(family_roi)
    mouse_data.to_csv(output_dir / "mouse_level_analysis_dataset.csv", index=False)

    descriptive_frames = []
    for family in ("cumulative", "consecutive"):
        descriptive_frames.append(
            describe_mouse_metric(mouse_data, family, "median_displacement_um", "Median displacement (µm)")
        )
        descriptive_frames.append(
            describe_mouse_metric(mouse_data, family, "p95_displacement_um", "95th percentile displacement (µm)")
        )
        descriptive_frames.append(
            describe_mouse_metric(mouse_data, family, "expansion_burden", "Expansion burden (fraction)")
        )
        descriptive_frames.append(
            describe_mouse_metric(mouse_data, family, "compression_burden", "Compression burden (fraction)")
        )
    descriptive_frames.append(
        describe_mouse_metric(
            mouse_data, "cumulative", "net_volume_change_percent", "Net volume change (%)"
        )
    )
    descriptive = pd.concat(descriptive_frames, ignore_index=True)
    descriptive.to_csv(output_dir / "descriptive_statistics.csv", index=False)

    rscript = resolve_rscript(args.rscript)
    (output_dir / "kenward_roger_mixed_model.R").write_text(
        KENWARD_ROGER_R_SCRIPT.strip() + "\n", encoding="utf-8"
    )
    mixed_models = [
        fit_nested_mixed_model(
            cumulative_roi,
            "cumulative",
            "median_displacement_um",
            "cumulative_displacement",
            "Median displacement (µm)",
            "identity",
            rscript,
        ),
        fit_nested_mixed_model(
            consecutive_roi,
            "consecutive",
            "median_displacement_um",
            "consecutive_displacement",
            "Median displacement (µm)",
            "identity",
            rscript,
        ),
        fit_nested_mixed_model(
            cumulative_roi,
            "cumulative",
            "net_volume_change_percent",
            "cumulative_volume",
            "Net volume change (%)",
            "identity",
            rscript,
        ),
    ]
    with (output_dir / "mixed_model_summaries.txt").open("w", encoding="utf-8") as stream:
        for model in mixed_models:
            stream.write(f"{model.name.upper()}\n{'=' * len(model.name)}\n")
            stream.write(f"Formula: {model.formula}\n")
            stream.write(f"Success: {model.success}\n")
            stream.write(
                f"Overall Kenward-Roger F test: F={model.overall_statistic}, "
                f"numerator df={model.overall_df}, denominator df={model.denominator_df}, "
                f"p={model.overall_p}\n"
            )
            if model.message:
                stream.write(f"Message: {model.message}\n")
            stream.write(model.summary_text + "\n\n")

    failed_models = [model for model in mixed_models if not model.success]
    if failed_models:
        details = "\n".join(f"- {model.name}: {model.message}" for model in failed_models)
        raise RuntimeError(
            "The primary Kenward-Roger mixed-model analysis did not complete:\n"
            f"{details}\nSee mixed_model_summaries.txt for details."
        )

    statistical_rows: list[dict] = []
    for model in mixed_models:
        model_subset = family_roi[family_roi["family"] == model.analysis_family]
        statistical_rows.append(
            {
                "analysis": model.analysis_family,
                "outcome": model.outcome_label,
                "test": "Nested LMM, Kenward-Roger F test",
                "contrast": "Overall comparison effect",
                "estimate": model.overall_statistic,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "p_value": model.overall_p,
                "p_adjusted": model.overall_p,
                "numerator_df": model.overall_df,
                "denominator_df": model.denominator_df,
                "test_statistic": model.overall_statistic,
                "n_mice": int(model_subset["mouse_id"].nunique()),
                "n_rois": int(model_subset["roi_uid"].nunique()),
                "n_observations": int(len(model_subset)),
                "effect_measure": "overall F statistic",
                "interpretation_scope": "primary ROI-level nested mixed model",
                "model_success": model.success,
                "model_message": model.message,
            }
        )
        statistical_rows.extend(model.contrast_rows)

    statistical_rows.extend(
        paired_nonparametric_results(
            mouse_data, "cumulative", "median_displacement_um", "Median displacement (µm)"
        )
    )
    statistical_rows.extend(
        paired_nonparametric_results(
            mouse_data, "consecutive", "median_displacement_um", "Median displacement (µm)"
        )
    )
    statistical_rows.extend(
        paired_nonparametric_results(
            mouse_data, "cumulative", "net_volume_change_percent", "Net volume change (%)"
        )
    )
    statistical_rows.extend(axis_anisotropy_results(mouse_data))
    stats_table = pd.DataFrame(statistical_rows)
    stats_table.to_csv(output_dir / "statistical_results.csv", index=False)

    diagnostic_rows = []
    for model in mixed_models:
        for observation, (fitted, residual, standardized) in enumerate(
            zip(model.fitted_values, model.residuals, model.standardized_residuals), start=1
        ):
            diagnostic_rows.append(
                {
                    "model": model.name,
                    "observation": observation,
                    "fitted_value": fitted,
                    "residual": residual,
                    "standardized_residual": standardized,
                    "shapiro_w": model.shapiro_w,
                    "shapiro_p": model.shapiro_p,
                }
            )
    pd.DataFrame(diagnostic_rows).to_csv(
        output_dir / "mixed_model_residual_diagnostics.csv", index=False
    )

    cumulative_mouse = mouse_data[mouse_data["family"] == "cumulative"]
    consecutive_mouse = mouse_data[mouse_data["family"] == "consecutive"]
    figure_displacement(
        cumulative_roi,
        consecutive_roi,
        cumulative_mouse,
        consecutive_mouse,
        stats_table,
        output_dir,
        args.dpi,
    )
    figure_axis_analysis(mouse_data, stats_table, output_dir, args.dpi)
    figure_jacobian_burden(mouse_data, output_dir, args.dpi)
    figure_qc(data, output_dir, args.dpi)
    figure_mixed_model_diagnostics(mixed_models, output_dir, args.dpi)

    cumulative_desc = descriptive[
        (descriptive["family"] == "cumulative")
        & (descriptive["outcome"] == "Median displacement (µm)")
    ]
    consecutive_desc = descriptive[
        (descriptive["family"] == "consecutive")
        & (descriptive["outcome"] == "Median displacement (µm)")
    ]
    volume_desc = descriptive[
        (descriptive["family"] == "cumulative")
        & (descriptive["outcome"] == "Net volume change (%)")
    ]
    interpretations = build_interpretations(
        cumulative_desc,
        consecutive_desc,
        volume_desc,
        stats_table,
        mixed_models,
        mouse_data,
        args.expansion_threshold,
        args.compression_threshold,
    )
    write_html_report(
        output_dir / "analysis_report.html",
        data,
        mouse_data,
        descriptive,
        stats_table,
        mixed_models,
        interpretations,
        args.expansion_threshold,
        args.compression_threshold,
        args.displacement_threshold_um,
    )

    run_config = {
        "program": Path(__file__).name,
        "version": VERSION,
        "input_root": str(input_root),
        "output_dir": str(output_dir),
        "metadata": str(args.metadata.resolve()) if args.metadata else None,
        "primary_baseline_day": args.primary_baseline_day,
        "expansion_threshold": args.expansion_threshold,
        "compression_threshold": args.compression_threshold,
        "displacement_threshold_um": args.displacement_threshold_um,
        "rscript": str(rscript),
        "primary_inference": "Nested LMM with Kenward-Roger degrees of freedom",
        "displacement_model_scale": "original micrometre scale",
        "volume_model_scale": "original percentage-point scale",
        "n_discovered_results": int(len(data)),
        "n_included_results": int(data["include"].sum()),
        "n_mice": int(data.loc[data["include"], "mouse_id"].nunique()),
        "n_mouse_specific_rois": int(data.loc[data["include"], "roi_uid"].nunique()),
    }
    (output_dir / "analysis_run_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    print("Finished longitudinal deformation analysis.")
    print(f"Results: {output_dir}")
    print(f"Included mice: {run_config['n_mice']}")
    print(f"Included mouse-specific ROIs: {run_config['n_mouse_specific_rois']}")
    print(f"Included registered comparisons: {run_config['n_included_results']}")
    print(f"Open: {output_dir / 'analysis_report.html'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
