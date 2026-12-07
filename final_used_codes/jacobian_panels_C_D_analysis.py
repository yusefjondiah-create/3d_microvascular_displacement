#!/usr/bin/env python3
"""Create the Jacobian analyses and journal figure panels C and D.

Input
-----
The ROI-level CSV produced by the calibrated Jacobian classification pipeline,
normally named:

    01_roi_level_category_percentages.csv

Required columns
----------------
    mouse_id
    roi_id
    reference_day
    target_day
    compression_burden_percent
    expansion_burden_percent

The script reads ``no_detectable_change_percent`` when present. Otherwise it
calculates it as 100 - compression - expansion. All three category fractions
must use the same denominator of positive, finite, supported voxels.

Scientific separation
---------------------
Panel C asks whether detected deformation burden exceeds the nominal frequency
expected outside the empirical 95% validation-error limits. It is explicitly
an ROI-level sensitivity analysis:

    compression benchmark       = 2.5%
    expansion benchmark         = 2.5%
    total detected benchmark    = 5.0%

Panel D asks whether category prevalence changes across imaging intervals.
ROIs are first summarized within each mouse. The mouse is the independent
biological unit. Panel D therefore uses mouse-level repeated-measures Friedman
tests and does not show repeated nonsignificant pairwise brackets.

Typical use
-----------
python jacobian_panels_C_D_analysis.py \
    calibrated_jacobian_real_data_analysis/01_roi_level_category_percentages.csv \
    --overwrite

Dependencies
------------
python -m pip install numpy pandas scipy matplotlib
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats


VERSION = "2.0.0"
ARROW = "→"

COLORS = {
    "navy": "#14263D",
    "teal": "#168C95",
    "purple": "#7057A3",
    "coral": "#E8836B",
    "gray": "#8A929A",
    "light_gray": "#D9DEE3",
    "background": "#F7F8FA",
    "grid": "#DCE2E7",
}

C_OUTCOMES = {
    "compression_burden_percent": {
        "label": "Compression",
        "benchmark": 2.5,
        "color": COLORS["teal"],
    },
    "total_detected_change_percent": {
        "label": "Total detected change",
        "benchmark": 5.0,
        "color": COLORS["purple"],
    },
    "expansion_burden_percent": {
        "label": "Expansion",
        "benchmark": 2.5,
        "color": COLORS["coral"],
    },
}

D_OUTCOMES = {
    "compression_burden_percent": {
        "label": "Compression",
        "color": COLORS["teal"],
    },
    "no_detectable_change_percent": {
        "label": "No detectable volume change",
        "color": COLORS["gray"],
    },
    "expansion_burden_percent": {
        "label": "Expansion",
        "color": COLORS["coral"],
    },
}

ALL_OUTCOMES = [
    "compression_burden_percent",
    "no_detectable_change_percent",
    "expansion_burden_percent",
    "total_detected_change_percent",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse and plot Jacobian results for manuscript panels C and D."
    )
    parser.add_argument(
        "roi_csv",
        nargs="?",
        type=Path,
        help="ROI-level calibrated Jacobian category CSV",
    )
    parser.add_argument(
        "--roi-aggregation",
        choices=("median", "mean"),
        default="median",
        help="Method used to summarize multiple ROIs within each mouse. Default: median.",
    )
    parser.add_argument("--primary-baseline-day", type=int, default=1)
    parser.add_argument("--compression-null", type=float, default=2.5)
    parser.add_argument("--expansion-null", type=float, default=2.5)
    parser.add_argument("--total-null", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.primary_baseline_day < 0:
        parser.error("--primary-baseline-day must be non-negative")
    for name in ("compression_null", "expansion_null", "total_null"):
        if not 0 <= getattr(args, name) <= 100:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 100")
    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    return args


def choose_paths(args: argparse.Namespace) -> argparse.Namespace:
    if args.roi_csv is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError as exc:
            raise SystemExit("Supply roi_csv on the command line.") from exc
        root = tk.Tk()
        root.withdraw()
        selected = filedialog.askopenfilename(
            title="Select 01_roi_level_category_percentages.csv",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
        )
        root.destroy()
        args.roi_csv = Path(selected) if selected else None
    if args.roi_csv is None:
        raise SystemExit("File selection was cancelled.")

    args.roi_csv = args.roi_csv.expanduser().resolve()
    if args.output_dir is None:
        args.output_dir = args.roi_csv.parent / "jacobian_panels_C_D"
    else:
        args.output_dir = args.output_dir.expanduser().resolve()
    return args


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.edgecolor": COLORS["navy"],
            "axes.linewidth": 0.9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def normalize_bool(value: object) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {
        "1", "true", "yes", "y", "include", "included"
    }


def prepare_roi_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    data = pd.read_csv(path)
    required = {
        "mouse_id",
        "roi_id",
        "reference_day",
        "target_day",
        "compression_burden_percent",
        "expansion_burden_percent",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError("Input CSV is missing columns: " + ", ".join(missing))

    data = data.copy()
    if "include" in data.columns:
        data = data[data["include"].map(normalize_bool)].copy()
    if data.empty:
        raise ValueError("No included observations remain")

    data["mouse_id"] = data["mouse_id"].astype(str).str.strip()
    data["roi_id"] = data["roi_id"].astype(str).str.strip()
    if "roi_uid" not in data.columns:
        data["roi_uid"] = data["mouse_id"] + ":" + data["roi_id"]
    else:
        missing_uid = data["roi_uid"].isna() | data["roi_uid"].astype(str).str.strip().eq("")
        data.loc[missing_uid, "roi_uid"] = (
            data.loc[missing_uid, "mouse_id"] + ":" + data.loc[missing_uid, "roi_id"]
        )
        data["roi_uid"] = data["roi_uid"].astype(str).str.strip()

    data["reference_day"] = pd.to_numeric(
        data["reference_day"], errors="raise"
    ).astype(int)
    data["target_day"] = pd.to_numeric(
        data["target_day"], errors="raise"
    ).astype(int)
    if (data["target_day"] <= data["reference_day"]).any():
        raise ValueError("Every target day must follow its reference day")

    data["comparison"] = (
        "D" + data["reference_day"].astype(str)
        + ARROW
        + "D" + data["target_day"].astype(str)
    )

    numeric_columns = [
        "compression_burden_percent",
        "expansion_burden_percent",
    ]
    middle_aliases = [
        "no_detectable_change_percent",
        "no_detectable_volume_change_percent",
    ]
    middle_source = next((name for name in middle_aliases if name in data.columns), None)
    if middle_source is not None:
        data["no_detectable_change_percent"] = pd.to_numeric(
            data[middle_source], errors="coerce"
        )
        numeric_columns.append("no_detectable_change_percent")

    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        invalid = data[column].notna() & ~data[column].between(0, 100)
        if invalid.any():
            raise ValueError(f"{column} contains values outside 0 to 100")

    calculated_middle = (
        100.0
        - data["compression_burden_percent"]
        - data["expansion_burden_percent"]
    )
    if middle_source is None:
        data["no_detectable_change_percent"] = calculated_middle
    else:
        discrepancy = (
            data["no_detectable_change_percent"] - calculated_middle
        ).abs()
        if discrepancy.dropna().max() > 0.25:
            raise ValueError(
                "Compression, no-detectable-change, and expansion percentages "
                "do not share a common denominator or do not sum to 100%."
            )

    data["total_detected_change_percent"] = (
        data["compression_burden_percent"]
        + data["expansion_burden_percent"]
    )
    data["category_sum_percent"] = (
        data["compression_burden_percent"]
        + data["no_detectable_change_percent"]
        + data["expansion_burden_percent"]
    )
    if (data["category_sum_percent"] - 100.0).abs().dropna().max() > 0.25:
        raise ValueError("Jacobian category percentages do not sum to approximately 100%")

    duplicate = data.duplicated(
        ["mouse_id", "roi_uid", "reference_day", "target_day"], keep=False
    )
    if duplicate.any():
        print(
            "WARNING: duplicate ROI-comparison rows were found. Their percentages "
            "will be summarized by the median.",
            file=sys.stderr,
        )
    return data


def add_analysis_families(data: pd.DataFrame, baseline_day: int) -> pd.DataFrame:
    cumulative = data[data["reference_day"] == baseline_day].copy()
    cumulative["family"] = "cumulative"
    consecutive = data[
        (data["target_day"] - data["reference_day"]) == 1
    ].copy()
    consecutive["family"] = "consecutive"
    combined = pd.concat([cumulative, consecutive], ignore_index=True)
    if combined.empty:
        raise ValueError("No cumulative or consecutive comparisons were found")
    return combined


def comparison_order(data: pd.DataFrame) -> list[str]:
    if data.empty:
        return []
    return (
        data[["comparison", "reference_day", "target_day"]]
        .drop_duplicates()
        .sort_values(["target_day", "reference_day"])["comparison"]
        .tolist()
    )


def roi_level_data(family_data: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "family",
        "comparison",
        "reference_day",
        "target_day",
        "mouse_id",
        "roi_uid",
    ]
    roi = (
        family_data.groupby(group_columns, as_index=False)[ALL_OUTCOMES]
        .median()
    )
    roi["category_sum_percent"] = (
        roi["compression_burden_percent"]
        + roi["no_detectable_change_percent"]
        + roi["expansion_burden_percent"]
    )
    return roi


def mouse_level_data(roi_data: pd.DataFrame, aggregation: str) -> pd.DataFrame:
    agg = "median" if aggregation == "median" else "mean"
    group_columns = [
        "family",
        "comparison",
        "reference_day",
        "target_day",
        "mouse_id",
    ]
    mouse = (
        roi_data.groupby(group_columns, as_index=False)[ALL_OUTCOMES]
        .agg(agg)
    )
    counts = (
        roi_data.groupby(group_columns)["roi_uid"]
        .nunique()
        .rename("n_rois_aggregated")
        .reset_index()
    )
    mouse = mouse.merge(counts, on=group_columns, how="left")
    mouse["category_sum_percent"] = (
        mouse["compression_burden_percent"]
        + mouse["no_detectable_change_percent"]
        + mouse["expansion_burden_percent"]
    )
    return mouse


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    values = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(values.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    if not finite.size:
        return adjusted.tolist()
    ordered = finite[np.argsort(values[finite])]
    running = 0.0
    m = len(ordered)
    for rank, index in enumerate(ordered):
        current = min(1.0, (m - rank) * values[index])
        running = max(running, current)
        adjusted[index] = running
    return adjusted.tolist()


def exact_signed_rank(values: np.ndarray, null: float) -> dict:
    """Two-sided Wilcoxon signed-rank test with exact sign enumeration."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    differences = values - float(null)
    tolerance = np.finfo(float).eps * 100
    nonzero = differences[np.abs(differences) > tolerance]
    n_zero = int(len(differences) - len(nonzero))
    result = {
        "n_total": int(len(differences)),
        "n_nonzero": int(len(nonzero)),
        "n_zero": n_zero,
        "wilcoxon_W": float("nan"),
        "p_value": float("nan"),
        "method": "not estimable",
    }
    if len(nonzero) == 0:
        result.update(
            {
                "wilcoxon_W": 0.0,
                "p_value": 1.0,
                "method": "all differences zero",
            }
        )
        return result

    ranks = stats.rankdata(np.abs(nonzero), method="average")
    w_plus = float(ranks[nonzero > 0].sum())
    rank_sum = float(ranks.sum())
    w_minus = rank_sum - w_plus
    result["wilcoxon_W"] = min(w_plus, w_minus)

    if len(nonzero) <= 20:
        possible = np.zeros(1 << len(nonzero), dtype=float)
        for mask in range(1 << len(nonzero)):
            total = 0.0
            for index, rank in enumerate(ranks):
                if mask & (1 << index):
                    total += rank
            possible[mask] = total
        center = rank_sum / 2.0
        observed_distance = abs(w_plus - center)
        p_value = np.mean(
            np.abs(possible - center) >= observed_distance - 1e-12
        )
        result.update(
            {
                "p_value": float(min(1.0, p_value)),
                "method": "exact two-sided sign enumeration",
            }
        )
    else:
        test = stats.wilcoxon(
            nonzero,
            zero_method="wilcox",
            correction=False,
            alternative="two-sided",
            method="approx",
        )
        result.update(
            {
                "p_value": float(test.pvalue),
                "method": "normal approximation",
            }
        )
    return result


def benchmark_tests(roi_data: pd.DataFrame) -> pd.DataFrame:
    """Panel C tests. ROIs are treated as units and labelled sensitivity analysis."""
    rows: list[dict] = []
    for family in ("cumulative", "consecutive"):
        family_data = roi_data[roi_data["family"] == family]
        for outcome, details in C_OUTCOMES.items():
            outcome_rows = []
            for comparison, group in family_data.groupby("comparison", sort=False):
                values = group[outcome].dropna().to_numpy(float)
                test = exact_signed_rank(values, float(details["benchmark"]))
                outcome_rows.append(
                    {
                        "analysis_role": "ROI-level sensitivity analysis",
                        "family": family,
                        "comparison": comparison,
                        "reference_day": int(group["reference_day"].iloc[0]),
                        "target_day": int(group["target_day"].iloc[0]),
                        "outcome": outcome,
                        "outcome_label": details["label"],
                        "null_percent": float(details["benchmark"]),
                        "n_rois": int(len(values)),
                        "n_mice_represented": int(group["mouse_id"].nunique()),
                        "median_percent": (
                            float(np.median(values)) if len(values) else np.nan
                        ),
                        "q25_percent": (
                            float(np.percentile(values, 25)) if len(values) else np.nan
                        ),
                        "q75_percent": (
                            float(np.percentile(values, 75)) if len(values) else np.nan
                        ),
                        "median_difference_percentage_points": (
                            float(np.median(values - details["benchmark"]))
                            if len(values) else np.nan
                        ),
                        **test,
                    }
                )
            adjusted = holm_adjust(row["p_value"] for row in outcome_rows)
            for row, corrected in zip(outcome_rows, adjusted):
                row["p_holm_across_intervals"] = corrected
            rows.extend(outcome_rows)
    return pd.DataFrame(rows).sort_values(
        ["family", "outcome", "target_day", "reference_day"]
    )


def friedman_interval_tests(mouse_data: pd.DataFrame) -> pd.DataFrame:
    """Panel D tests. Mouse-level repeated-measures inference."""
    rows: list[dict] = []
    for family in ("cumulative", "consecutive"):
        subset = mouse_data[mouse_data["family"] == family]
        order = comparison_order(subset)
        family_rows = []
        for outcome, details in D_OUTCOMES.items():
            pivot = subset.pivot_table(
                index="mouse_id",
                columns="comparison",
                values=outcome,
                aggfunc="median",
            ).reindex(columns=order)
            complete = pivot.dropna()
            if len(order) >= 3 and len(complete) >= 2:
                result = stats.friedmanchisquare(
                    *[complete[level].to_numpy(float) for level in order]
                )
                statistic = float(result.statistic)
                p_value = float(result.pvalue)
                status = "fitted"
            else:
                statistic = np.nan
                p_value = np.nan
                status = "requires at least 3 intervals and 2 complete mice"
            family_rows.append(
                {
                    "analysis_role": "primary mouse-level interval analysis",
                    "family": family,
                    "outcome": outcome,
                    "outcome_label": details["label"],
                    "test": "Friedman repeated-measures test",
                    "n_complete_mice": int(len(complete)),
                    "n_intervals": int(len(order)),
                    "statistic": statistic,
                    "p_value": p_value,
                    "status": status,
                }
            )
        adjusted = holm_adjust(row["p_value"] for row in family_rows)
        for row, corrected in zip(family_rows, adjusted):
            row["p_holm_across_categories"] = corrected
        rows.extend(family_rows)
    return pd.DataFrame(rows)


def conditional_posthoc_tests(
    mouse_data: pd.DataFrame,
    overall_tests: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Run paired post hoc tests only after a significant overall Friedman test."""
    columns = [
        "family", "outcome", "outcome_label", "left", "right",
        "n_paired_mice", "median_difference_right_minus_left_percentage_points",
        "wilcoxon_W", "p_unadjusted", "p_holm", "method",
    ]
    rows: list[dict] = []
    for _, overall in overall_tests.iterrows():
        if not np.isfinite(overall["p_value"]) or overall["p_value"] >= alpha:
            continue
        family = str(overall["family"])
        outcome = str(overall["outcome"])
        subset = mouse_data[mouse_data["family"] == family]
        order = comparison_order(subset)
        pivot = subset.pivot_table(
            index="mouse_id",
            columns="comparison",
            values=outcome,
            aggfunc="median",
        ).reindex(columns=order)
        current = []
        for left, right in itertools.combinations(order, 2):
            paired = pivot[[left, right]].dropna()
            difference = (
                paired[right].to_numpy(float) - paired[left].to_numpy(float)
            )
            test = exact_signed_rank(difference, 0.0)
            current.append(
                {
                    "family": family,
                    "outcome": outcome,
                    "outcome_label": overall["outcome_label"],
                    "left": left,
                    "right": right,
                    "n_paired_mice": int(len(paired)),
                    "median_difference_right_minus_left_percentage_points": (
                        float(np.median(difference)) if len(difference) else np.nan
                    ),
                    "wilcoxon_W": test["wilcoxon_W"],
                    "p_unadjusted": test["p_value"],
                    "method": test["method"],
                }
            )
        adjusted = holm_adjust(row["p_unadjusted"] for row in current)
        for row, corrected in zip(current, adjusted):
            row["p_holm"] = corrected
        rows.extend(current)
    return pd.DataFrame(rows, columns=columns)


def p_text(value: float) -> str:
    if not np.isfinite(value):
        return "not estimable"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def benchmark_p_summary(
    tests: pd.DataFrame,
    family: str,
    outcome: str,
) -> str:
    values = tests.loc[
        (tests["family"] == family) & (tests["outcome"] == outcome),
        "p_holm_across_intervals",
    ].dropna().to_numpy(float)
    if not len(values):
        return "Holm P not estimable"
    if np.ptp(values) < 5e-4:
        return f"Holm P = {p_text(float(values[0]))} for all intervals"
    if np.all(values >= 0.05):
        return f"all Holm P ≥ {p_text(float(np.min(values)))}"
    return f"Holm P range {p_text(float(np.min(values)))}–{p_text(float(np.max(values)))}"


def common_c_ylim(roi_data: pd.DataFrame, outcome: str, benchmark: float) -> tuple[float, float]:
    values = roi_data[outcome].dropna().to_numpy(float)
    maximum = max(float(np.max(values)) if len(values) else 0.0, benchmark)
    upper = max(15.0, math.ceil((maximum * 1.12 + 2.0) / 10.0) * 10.0)
    return 0.0, min(100.0, upper)


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8, alpha=0.75)
    ax.set_axisbelow(True)


def plot_panel_c_axis(
    ax: plt.Axes,
    roi_data: pd.DataFrame,
    benchmark_results: pd.DataFrame,
    family: str,
    outcome: str,
    show_ylabel: bool,
    ylim: tuple[float, float],
) -> None:
    details = C_OUTCOMES[outcome]
    subset = roi_data[roi_data["family"] == family]
    order = comparison_order(subset)
    x = np.arange(len(order), dtype=float)
    color = str(details["color"])

    for _, group in subset.groupby("roi_uid"):
        indexed = group.set_index("comparison")
        y = np.asarray(
            [indexed.loc[level, outcome] if level in indexed.index else np.nan for level in order],
            dtype=float,
        )
        ax.plot(x, y, color=color, alpha=0.20, linewidth=0.9, zorder=1)

    medians, q25, q75 = [], [], []
    for position, level in enumerate(order):
        values = subset.loc[subset["comparison"] == level, outcome].dropna().to_numpy(float)
        jitter = np.linspace(-0.07, 0.07, len(values)) if len(values) > 1 else np.zeros(len(values))
        ax.scatter(
            np.full(len(values), position) + jitter,
            values,
            s=30,
            facecolors="white",
            edgecolors=color,
            linewidths=1.0,
            alpha=0.95,
            zorder=3,
        )
        medians.append(float(np.median(values)) if len(values) else np.nan)
        q25.append(float(np.percentile(values, 25)) if len(values) else np.nan)
        q75.append(float(np.percentile(values, 75)) if len(values) else np.nan)

    ax.fill_between(x, q25, q75, color=color, alpha=0.16, zorder=0)
    ax.plot(
        x,
        medians,
        color=COLORS["navy"],
        marker="o",
        markersize=6,
        linewidth=2.4,
        zorder=4,
    )
    ax.axhline(
        float(details["benchmark"]),
        color=COLORS["gray"],
        linestyle="--",
        linewidth=1.5,
        zorder=2,
    )

    summary = benchmark_p_summary(benchmark_results, family, outcome)
    ax.set_title(
        f"{details['label']}\nvs {details['benchmark']:g}% benchmark: {summary}",
        loc="left",
        fontweight="bold",
        pad=9,
    )
    ax.set_xticks(x, order)
    ax.set_ylim(*ylim)
    ax.set_ylabel("Supported voxels (%)" if show_ylabel else "")
    style_axis(ax)


def plot_panel_d_axis(
    ax: plt.Axes,
    roi_data: pd.DataFrame,
    mouse_data: pd.DataFrame,
    overall_tests: pd.DataFrame,
    family: str,
    outcome: str,
    show_ylabel: bool,
) -> None:
    details = D_OUTCOMES[outcome]
    roi_subset = roi_data[roi_data["family"] == family]
    mouse_subset = mouse_data[mouse_data["family"] == family]
    order = comparison_order(mouse_subset)
    x = np.arange(len(order), dtype=float)
    color = str(details["color"])

    for position, level in enumerate(order):
        values = roi_subset.loc[
            roi_subset["comparison"] == level, outcome
        ].dropna().to_numpy(float)
        jitter = np.linspace(-0.075, 0.075, len(values)) if len(values) > 1 else np.zeros(len(values))
        ax.scatter(
            np.full(len(values), position) + jitter,
            values,
            s=24,
            facecolors="white",
            edgecolors=COLORS["gray"],
            linewidths=0.8,
            alpha=0.62,
            zorder=2,
        )

    for _, group in mouse_subset.groupby("mouse_id"):
        indexed = group.set_index("comparison")
        y = np.asarray(
            [indexed.loc[level, outcome] if level in indexed.index else np.nan for level in order],
            dtype=float,
        )
        ax.plot(
            x,
            y,
            color=color,
            alpha=0.28,
            linewidth=1.0,
            marker="o",
            markersize=3,
            zorder=1,
        )

    medians, q25, q75 = [], [], []
    for level in order:
        values = mouse_subset.loc[
            mouse_subset["comparison"] == level, outcome
        ].dropna().to_numpy(float)
        medians.append(float(np.median(values)) if len(values) else np.nan)
        q25.append(float(np.percentile(values, 25)) if len(values) else np.nan)
        q75.append(float(np.percentile(values, 75)) if len(values) else np.nan)

    ax.fill_between(x, q25, q75, color=color, alpha=0.15, zorder=0)
    ax.plot(
        x,
        medians,
        color=COLORS["navy"],
        marker="o",
        markersize=6,
        linewidth=2.5,
        zorder=4,
    )

    test_row = overall_tests[
        (overall_tests["family"] == family)
        & (overall_tests["outcome"] == outcome)
    ]
    p_value = float(test_row.iloc[0]["p_value"]) if not test_row.empty else np.nan
    ax.set_title(
        f"{details['label']}\nFriedman P = {p_text(p_value)}",
        loc="left",
        fontweight="bold",
        pad=9,
    )
    ax.set_xticks(x, order)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Supported voxels (%)" if show_ylabel else "")
    style_axis(ax)


def make_figure(
    roi_data: pd.DataFrame,
    mouse_data: pd.DataFrame,
    benchmark_results: pd.DataFrame,
    interval_results: pd.DataFrame,
    output_dir: Path,
    dpi: int,
) -> None:
    n_mice = roi_data["mouse_id"].nunique()
    n_rois = roi_data["roi_uid"].nunique()
    fig = plt.figure(figsize=(17, 20), facecolor="white")
    grid = fig.add_gridspec(
        8,
        3,
        height_ratios=(0.26, 1.0, 1.0, 0.24, 0.26, 1.0, 1.0, 0.24),
        left=0.07,
        right=0.985,
        top=0.985,
        bottom=0.035,
        hspace=0.62,
        wspace=0.28,
    )

    c_header = fig.add_subplot(grid[0, :])
    c_header.axis("off")
    c_header.text(0.0, 0.72, "c", fontsize=28, fontweight="bold", color=COLORS["navy"])
    c_header.text(
        0.045,
        0.76,
        "Detected deformation burden versus validation-derived noise",
        fontsize=18,
        fontweight="bold",
        color=COLORS["navy"],
    )
    c_header.text(
        0.045,
        0.25,
        (
            f"ROI-level sensitivity analysis, N = {n_mice} mice, "
            f"n = {n_rois} mouse-specific ROIs. Exact two-sided Wilcoxon tests "
            "with Holm correction across intervals."
        ),
        fontsize=11,
        color=COLORS["gray"],
    )

    c_axes: dict[tuple[str, str], plt.Axes] = {}
    c_ylims = {
        outcome: common_c_ylim(roi_data, outcome, float(details["benchmark"]))
        for outcome, details in C_OUTCOMES.items()
    }
    for row_index, family in enumerate(("cumulative", "consecutive"), start=1):
        for column_index, outcome in enumerate(C_OUTCOMES):
            ax = fig.add_subplot(grid[row_index, column_index])
            c_axes[(family, outcome)] = ax
            plot_panel_c_axis(
                ax,
                roi_data,
                benchmark_results,
                family,
                outcome,
                show_ylabel=column_index == 0,
                ylim=c_ylims[outcome],
            )
        first_ax = c_axes[(family, next(iter(C_OUTCOMES)))]
        first_ax.text(
            -0.16,
            1.20,
            "Cumulative" if family == "cumulative" else "Consecutive",
            transform=first_ax.transAxes,
            fontsize=13,
            fontweight="bold",
            color=COLORS["navy"],
            ha="left",
            va="bottom",
        )

    c_footer = fig.add_subplot(grid[3, :])
    c_footer.axis("off")
    c_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", markerfacecolor="white",
            markeredgecolor=COLORS["gray"], label="Individual ROI"
        ),
        Line2D(
            [0], [0], color=COLORS["navy"], marker="o", linewidth=2.4,
            label="Median across ROIs"
        ),
        Patch(facecolor=COLORS["light_gray"], alpha=0.8, label="ROI IQR"),
        Line2D(
            [0], [0], color=COLORS["gray"], linestyle="--",
            label="Validation-derived benchmark"
        ),
    ]
    c_footer.legend(
        handles=c_handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=10.5,
    )
    c_footer.text(
        0.5,
        0.05,
        (
            "Benchmarks are the nominal false-positive frequencies beyond the empirical "
            "95% validation-error limits: 2.5% per tail and 5% combined. "
            "Shading shows the IQR across ROIs."
        ),
        ha="center",
        va="bottom",
        fontsize=10,
        color=COLORS["gray"],
    )

    d_header = fig.add_subplot(grid[4, :])
    d_header.axis("off")
    d_header.text(0.0, 0.72, "d", fontsize=28, fontweight="bold", color=COLORS["navy"])
    d_header.text(
        0.045,
        0.76,
        "Validation-aware deformation categories across imaging intervals",
        fontsize=18,
        fontweight="bold",
        color=COLORS["navy"],
    )
    d_header.text(
        0.045,
        0.25,
        (
            f"Primary mouse-level interval analysis, N = {n_mice} mice and "
            f"n = {n_rois} nested ROIs. Multiple ROIs within a mouse were summarized "
            "before repeated-measures testing."
        ),
        fontsize=11,
        color=COLORS["gray"],
    )

    d_axes: dict[tuple[str, str], plt.Axes] = {}
    for row_index, family in enumerate(("cumulative", "consecutive"), start=5):
        for column_index, outcome in enumerate(D_OUTCOMES):
            ax = fig.add_subplot(grid[row_index, column_index])
            d_axes[(family, outcome)] = ax
            plot_panel_d_axis(
                ax,
                roi_data,
                mouse_data,
                interval_results,
                family,
                outcome,
                show_ylabel=column_index == 0,
            )
        first_ax = d_axes[(family, next(iter(D_OUTCOMES)))]
        family_tests = interval_results[interval_results["family"] == family]
        finite_p = family_tests["p_value"].dropna().to_numpy(float)
        if len(finite_p) and np.all(finite_p >= 0.05):
            status = f"No category differed across intervals, all P ≥ {p_text(float(np.min(finite_p)))}"
        else:
            status = "Overall interval tests shown in panel titles"
        first_ax.text(
            -0.16,
            1.20,
            (
                ("Cumulative" if family == "cumulative" else "Consecutive")
                + f"   |   {status}"
            ),
            transform=first_ax.transAxes,
            fontsize=13,
            fontweight="bold",
            color=COLORS["navy"],
            ha="left",
            va="bottom",
        )

    d_footer = fig.add_subplot(grid[7, :])
    d_footer.axis("off")
    d_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", markerfacecolor="white",
            markeredgecolor=COLORS["gray"], label="ROI value"
        ),
        Line2D(
            [0], [0], color=COLORS["gray"], marker="o", linewidth=1.0,
            label="Individual mouse summary"
        ),
        Line2D(
            [0], [0], color=COLORS["navy"], marker="o", linewidth=2.5,
            label="Median across mice"
        ),
        Patch(facecolor=COLORS["light_gray"], alpha=0.8, label="Mouse-level IQR"),
    ]
    d_footer.legend(
        handles=d_handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=10.5,
    )
    d_footer.text(
        0.5,
        0.05,
        (
            "Compression, no detectable volume change, and expansion use the same "
            "positive finite supported-voxel denominator and sum to approximately 100%. "
            "Shading shows the IQR across mouse-level summaries."
        ),
        ha="center",
        va="bottom",
        fontsize=10,
        color=COLORS["gray"],
    )

    stem = output_dir / "figure_5_panels_C_D_jacobian"
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, facecolor="white")
    fig.savefig(stem.with_suffix(".tif"), dpi=dpi, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), dpi=dpi, facecolor="white")
    plt.close(fig)


def descriptive_statistics(
    data: pd.DataFrame,
    unit_label: str,
) -> pd.DataFrame:
    rows: list[dict] = []
    for (family, comparison), group in data.groupby(
        ["family", "comparison"], sort=False
    ):
        for outcome in ALL_OUTCOMES:
            values = group[outcome].dropna().to_numpy(float)
            rows.append(
                {
                    "analysis_unit": unit_label,
                    "family": family,
                    "comparison": comparison,
                    "outcome": outcome,
                    "n_units": int(len(values)),
                    "median_percent": (
                        float(np.median(values)) if len(values) else np.nan
                    ),
                    "q25_percent": (
                        float(np.percentile(values, 25)) if len(values) else np.nan
                    ),
                    "q75_percent": (
                        float(np.percentile(values, 75)) if len(values) else np.nan
                    ),
                    "minimum_percent": (
                        float(np.min(values)) if len(values) else np.nan
                    ),
                    "maximum_percent": (
                        float(np.max(values)) if len(values) else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def write_caption(
    path: Path,
    n_mice: int,
    n_rois: int,
    aggregation: str,
) -> None:
    text = f"""DRAFT FIGURE CAPTION
====================

Figure 5C-D. Validation-aware analysis of local Jacobian-derived deformation burden across longitudinal imaging intervals.

Panel C shows the percentages of supported positive voxels classified as compression, expansion, or total detected change, defined as compression plus expansion. Cumulative comparisons use Day 1 as the reference, whereas consecutive comparisons represent session-to-session changes. Dashed horizontal lines show the nominal false-positive burden expected beyond the empirical 95% validation-error limits: 2.5% for compression, 2.5% for expansion, and 5% for total detected change. Open points and thin lines represent the {n_rois} mouse-specific ROIs from {n_mice} mice. Thick lines and shaded regions show the median and interquartile range across ROIs. Benchmark comparisons use two-sided one-sample Wilcoxon signed-rank tests with exact sign enumeration and Holm correction across intervals within each outcome and comparison family. This ROI-level analysis is a sensitivity analysis because multiple ROIs are nested within mice.

Panel D shows the prevalence of the three mutually exclusive Jacobian categories: compression, no detectable volume change at the validated analysis scale, and expansion. The categories use the same positive finite supported-voxel denominator and sum to approximately 100% after excluding invalid voxels. Open grey points show ROI values, thin coloured lines show individual mouse summaries after taking the {aggregation} across ROIs, and thick navy lines with shaded regions show the median and interquartile range across mice. Interval effects were tested using mouse-level Friedman repeated-measures tests. Repeated nonsignificant pairwise brackets are omitted. The middle category indicates values within the validation-derived uncertainty limits and does not establish true absence of local volume change.
"""
    path.write_text(text, encoding="utf-8")


def write_results_summary(
    path: Path,
    benchmark_results: pd.DataFrame,
    interval_results: pd.DataFrame,
    n_mice: int,
    n_rois: int,
) -> None:
    lines = [
        "JACOBIAN PANELS C AND D RESULTS",
        "================================",
        "",
        f"Script version: {VERSION}",
        f"Included mice: {n_mice}",
        f"Included mouse-specific ROIs: {n_rois}",
        "",
        "PANEL C: BURDEN VERSUS VALIDATION BENCHMARKS",
        "------------------------------------------------",
        "ROIs are treated as units for this explicitly labelled sensitivity analysis.",
    ]
    for family in ("cumulative", "consecutive"):
        lines.append("")
        lines.append(family.upper())
        for outcome, details in C_OUTCOMES.items():
            rows = benchmark_results[
                (benchmark_results["family"] == family)
                & (benchmark_results["outcome"] == outcome)
            ]
            lines.append(f"{details['label']} versus {details['benchmark']:g}%:")
            for _, row in rows.iterrows():
                lines.append(
                    f"  {row['comparison']}: median {row['median_percent']:.2f}% "
                    f"(IQR {row['q25_percent']:.2f}–{row['q75_percent']:.2f}), "
                    f"n={int(row['n_rois'])} ROIs, exact P={p_text(row['p_value'])}, "
                    f"Holm P={p_text(row['p_holm_across_intervals'])}."
                )

    lines.extend(
        [
            "",
            "PANEL D: CATEGORY PREVALENCE ACROSS INTERVALS",
            "------------------------------------------------",
            "Mouse-level summaries are the independent repeated-measures units.",
        ]
    )
    for _, row in interval_results.iterrows():
        lines.append(
            f"{row['family']}, {row['outcome_label']}: n={int(row['n_complete_mice'])} mice, "
            f"Friedman P={p_text(row['p_value'])}, "
            f"Holm-across-categories P={p_text(row['p_holm_across_categories'])}."
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def main() -> int:
    args = choose_paths(parse_args())
    configure_style()

    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output folder contains files: {args.output_dir}\n"
            "Use --overwrite or choose another --output-dir."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    C_OUTCOMES["compression_burden_percent"]["benchmark"] = args.compression_null
    C_OUTCOMES["expansion_burden_percent"]["benchmark"] = args.expansion_null
    C_OUTCOMES["total_detected_change_percent"]["benchmark"] = args.total_null

    raw = prepare_roi_data(args.roi_csv)
    families = add_analysis_families(raw, args.primary_baseline_day)
    roi = roi_level_data(families)
    mouse = mouse_level_data(roi, args.roi_aggregation)

    n_mice = int(roi["mouse_id"].nunique())
    n_rois = int(roi["roi_uid"].nunique())
    benchmark = benchmark_tests(roi)
    interval = friedman_interval_tests(mouse)
    posthoc = conditional_posthoc_tests(mouse, interval)

    roi.to_csv(args.output_dir / "01_roi_level_jacobian_values.csv", index=False)
    mouse.to_csv(args.output_dir / "02_mouse_level_jacobian_values.csv", index=False)
    descriptive_statistics(roi, "mouse-specific ROI").to_csv(
        args.output_dir / "03_roi_descriptive_statistics.csv", index=False
    )
    descriptive_statistics(mouse, "mouse").to_csv(
        args.output_dir / "04_mouse_descriptive_statistics.csv", index=False
    )
    benchmark.to_csv(
        args.output_dir / "05_panel_C_tests_vs_validation_benchmarks.csv",
        index=False,
    )
    interval.to_csv(
        args.output_dir / "06_panel_D_mouse_level_interval_tests.csv",
        index=False,
    )
    posthoc.to_csv(
        args.output_dir / "07_panel_D_conditional_posthoc_tests.csv",
        index=False,
    )

    make_figure(
        roi,
        mouse,
        benchmark,
        interval,
        args.output_dir,
        args.dpi,
    )
    write_caption(
        args.output_dir / "08_draft_figure_caption.txt",
        n_mice,
        n_rois,
        args.roi_aggregation,
    )
    write_results_summary(
        args.output_dir / "09_results_summary.txt",
        benchmark,
        interval,
        n_mice,
        n_rois,
    )

    config = {
        "script_version": VERSION,
        "input_csv": str(args.roi_csv),
        "output_dir": str(args.output_dir),
        "n_mice": n_mice,
        "n_mouse_specific_rois": n_rois,
        "roi_aggregation_for_mouse_summaries": args.roi_aggregation,
        "primary_baseline_day": args.primary_baseline_day,
        "compression_benchmark_percent": args.compression_null,
        "expansion_benchmark_percent": args.expansion_null,
        "total_detected_benchmark_percent": args.total_null,
        "panel_C_inference": (
            "ROI-level sensitivity analysis using exact two-sided one-sample "
            "Wilcoxon signed-rank tests with Holm correction across intervals."
        ),
        "panel_D_inference": (
            "Primary mouse-level repeated-measures Friedman tests after "
            f"{args.roi_aggregation} aggregation of ROIs within each mouse."
        ),
        "category_denominator": "positive finite supported voxels",
        "middle_category_interpretation": (
            "No detectable volume change at the validated analysis scale. "
            "This does not prove true zero local volume change."
        ),
    }
    (args.output_dir / "analysis_config.json").write_text(
        json.dumps(json_safe(config), indent=2), encoding="utf-8"
    )

    print("Jacobian panel C and D analysis finished.")
    print(f"Results: {args.output_dir}")
    print(f"Mice: {n_mice}")
    print(f"Mouse-specific ROIs: {n_rois}")
    print(f"Figure: {args.output_dir / 'figure_5_panels_C_D_jacobian.png'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
