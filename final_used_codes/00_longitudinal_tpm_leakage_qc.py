from __future__ import annotations

"""
Longitudinal TPM Leakage QC
===========================

First-stage QC tool for longitudinal two-photon vascular imaging.

Workflow
--------
1. Select a folder of TIFF files.
2. Files are grouped by subject + ROI + time point from names such as:
       window1_01753_14438_ROI1_d1.tif
3. All time points from one subject/ROI are displayed side-by-side in Napari.
4. One synchronized Z slider scrolls every time point.
5. For each time point, mark the first and last acceptable Z slice.
6. Optionally mark isolated bad slices.
7. Estimate integer Z offsets to D1/reference, with manual override.
8. Convert valid slices to the common reference coordinate system.
9. Find the longest continuous Z block valid in every time point.
10. Export each time point cropped to that same anatomical Z block.
11. Save all QC decisions to JSON and CSV.

This program does not normalize, resample, segment, denoise, or alter image
intensities. Those steps should follow this QC stage.

Dependencies
------------
numpy, pandas, tifffile, napari, qtpy
"""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import napari
import numpy as np
import pandas as pd
import tifffile
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

SERIES_INDEX = -1
CHANNEL_INDEX = 0
INPUT_SPACING_ZYX_UM = (0.9994, 0.3463, 0.3463)
MAX_AUTO_Z_SHIFT_SLICES = 40
PROFILE_XY_STRIDE = 8
DISPLAY_GAP_PIXELS = 25

FILENAME_RE = re.compile(
    r"^(?P<subject>.+?)_(?P<roi>ROI\d+).*?_(?P<day>d\d+)(?:_|\.|$)",
    re.IGNORECASE,
)

OUTPUT_SUBFOLDER = "longitudinal_qc_commonZ"
STATE_FILENAME = "longitudinal_qc_state.json"
SUMMARY_FILENAME = "longitudinal_qc_summary.csv"


@dataclass
class TimepointDecision:
    first_valid_z: Optional[int] = None
    last_valid_z: Optional[int] = None
    excluded_slices: list[int] | None = None
    z_offset_to_reference: int = 0
    offset_source: str = "unset"
    offset_score: Optional[float] = None

    def __post_init__(self):
        if self.excluded_slices is None:
            self.excluded_slices = []


@dataclass
class VolumeRecord:
    subject: str
    roi: str
    day: str
    path: Path


def day_number(day: str) -> int:
    m = re.search(r"\d+", day)
    return int(m.group()) if m else 9999


def parse_file(path: Path) -> Optional[VolumeRecord]:
    m = FILENAME_RE.match(path.name)
    if not m:
        return None
    return VolumeRecord(
        subject=m.group("subject"),
        roi=m.group("roi").upper(),
        day=m.group("day").lower(),
        path=path,
    )


def scan_folder(folder: Path) -> tuple[dict, list[Path]]:
    files = sorted(list(folder.glob("*.tif")) + list(folder.glob("*.tiff")))
    groups: dict[tuple[str, str], dict[str, Path]] = {}
    unmatched: list[Path] = []

    for path in files:
        rec = parse_file(path)
        if rec is None:
            unmatched.append(path)
            continue
        key = (rec.subject, rec.roi)
        groups.setdefault(key, {})
        if rec.day in groups[key]:
            raise RuntimeError(
                f"Duplicate file for {key}, {rec.day}:\n"
                f"{groups[key][rec.day]}\n{path}"
            )
        groups[key][rec.day] = path

    return dict(sorted(groups.items())), unmatched


# =============================================================================
# TIFF LOADING
# =============================================================================


def to_zcyx(data: np.ndarray, axes: str) -> np.ndarray:
    ax = list(axes)
    arr = data

    if "T" in ax:
        ti = ax.index("T")
        if arr.shape[ti] != 1:
            raise RuntimeError(
                f"Time axis >1 inside one TIFF is unsupported. "
                f"shape={arr.shape}, axes={axes}"
            )
        arr = np.take(arr, 0, axis=ti)
        ax.pop(ti)

    for needed in ("Z", "Y", "X"):
        if needed not in ax:
            raise RuntimeError(
                f"TIFF lacks {needed} axis. shape={arr.shape}, axes={axes}"
            )

    if "C" not in ax:
        arr = arr[np.newaxis, ...]
        ax = ["C"] + ax

    order = [ax.index(a) for a in ("Z", "C", "Y", "X")]
    return np.transpose(arr, order)


def load_selected_volume(path: Path) -> np.ndarray:
    with tifffile.TiffFile(path) as tif:
        n_series = len(tif.series)
        si = SERIES_INDEX if SERIES_INDEX >= 0 else n_series + SERIES_INDEX
        if not (0 <= si < n_series):
            raise RuntimeError(
                f"SERIES_INDEX={SERIES_INDEX} invalid for {path.name}."
            )
        series = tif.series[si]
        try:
            raw = series.asarray(out="memmap")
        except Exception:
            raw = series.asarray()
        zcyx = to_zcyx(raw, series.axes)
        if not (0 <= CHANNEL_INDEX < zcyx.shape[1]):
            raise RuntimeError(
                f"CHANNEL_INDEX={CHANNEL_INDEX} invalid for {path.name}."
            )
        vol = np.asarray(zcyx[:, CHANNEL_INDEX])

    if vol.ndim != 3:
        raise RuntimeError(f"Expected Z,Y,X. Got {vol.shape} for {path.name}")
    return vol


def robust_contrast_limits(volume: np.ndarray) -> tuple[float, float]:
    sample = volume[
        ::max(1, volume.shape[0] // 80),
        ::PROFILE_XY_STRIDE,
        ::PROFILE_XY_STRIDE,
    ]
    lo, hi = np.percentile(sample, [0.5, 99.8])
    if hi <= lo:
        hi = lo + 1
    return float(lo), float(hi)


# =============================================================================
# Z OFFSET ESTIMATION
# =============================================================================


def z_structure_profile(volume: np.ndarray) -> np.ndarray:
    sample = volume[:, ::PROFILE_XY_STRIDE, ::PROFILE_XY_STRIDE].astype(
        np.float32, copy=False
    )
    p50 = np.percentile(sample, 50, axis=(1, 2))
    p99 = np.percentile(sample, 99, axis=(1, 2))
    profile = p99 - p50

    med = np.median(profile)
    mad = 1.4826 * np.median(np.abs(profile - med))
    if mad > 0:
        profile = (profile - med) / mad
    else:
        std = np.std(profile)
        if std > 0:
            profile = (profile - np.mean(profile)) / std
    return profile.astype(np.float32)


def valid_slice_mask(nz: int, decision: TimepointDecision) -> np.ndarray:
    mask = np.ones(nz, dtype=bool)
    first = 0 if decision.first_valid_z is None else int(decision.first_valid_z)
    last = nz - 1 if decision.last_valid_z is None else int(decision.last_valid_z)
    first = max(0, min(first, nz - 1))
    last = max(0, min(last, nz - 1))
    mask[:first] = False
    mask[last + 1 :] = False
    for z in decision.excluded_slices:
        if 0 <= z < nz:
            mask[z] = False
    return mask


def estimate_offset_to_reference(
    reference_profile: np.ndarray,
    target_profile: np.ndarray,
    reference_valid: np.ndarray,
    target_valid: np.ndarray,
    max_shift: int,
) -> tuple[int, float]:
    """Return offset where reference_z = target_z + offset."""
    best_offset = 0
    best_score = -np.inf
    nr = len(reference_profile)
    nt = len(target_profile)

    for offset in range(-max_shift, max_shift + 1):
        target_idx = np.arange(nt)
        ref_idx = target_idx + offset
        inside = (ref_idx >= 0) & (ref_idx < nr)
        if not np.any(inside):
            continue
        t = target_idx[inside]
        r = ref_idx[inside]
        keep = target_valid[t] & reference_valid[r]
        t = t[keep]
        r = r[keep]
        if len(t) < 12:
            continue

        a = reference_profile[r].astype(np.float64)
        b = target_profile[t].astype(np.float64)
        if np.std(a) == 0 or np.std(b) == 0:
            continue
        score = float(np.corrcoef(a, b)[0, 1])
        if np.isfinite(score) and score > best_score:
            best_score = score
            best_offset = offset

    return int(best_offset), float(best_score)


# =============================================================================
# COMMON-Z LOGIC
# =============================================================================


def mapped_valid_reference_slices(
    nz: int, decision: TimepointDecision
) -> set[int]:
    local = np.where(valid_slice_mask(nz, decision))[0]
    mapped = local + int(decision.z_offset_to_reference)
    return set(int(v) for v in mapped)


def longest_contiguous_run(values: set[int]) -> Optional[tuple[int, int]]:
    if not values:
        return None
    ordered = sorted(values)
    best_start = best_end = ordered[0]
    cur_start = cur_end = ordered[0]

    for value in ordered[1:]:
        if value == cur_end + 1:
            cur_end = value
        else:
            if cur_end - cur_start > best_end - best_start:
                best_start, best_end = cur_start, cur_end
            cur_start = cur_end = value

    if cur_end - cur_start > best_end - best_start:
        best_start, best_end = cur_start, cur_end

    return int(best_start), int(best_end)


def common_reference_interval(
    volumes: dict[str, np.ndarray],
    decisions: dict[str, TimepointDecision],
) -> Optional[tuple[int, int]]:
    common: Optional[set[int]] = None
    for day, vol in volumes.items():
        mapped = mapped_valid_reference_slices(vol.shape[0], decisions[day])
        common = mapped if common is None else common.intersection(mapped)
    return longest_contiguous_run(common or set())


def decision_from_dict(data: dict) -> TimepointDecision:
    return TimepointDecision(
        first_valid_z=data.get("first_valid_z"),
        last_valid_z=data.get("last_valid_z"),
        excluded_slices=list(data.get("excluded_slices", [])),
        z_offset_to_reference=int(data.get("z_offset_to_reference", 0)),
        offset_source=str(data.get("offset_source", "unset")),
        offset_score=data.get("offset_score"),
    )


# =============================================================================
# APPLICATION
# =============================================================================


class LongitudinalQC:
    def __init__(self, folder: Path):
        self.folder = folder
        self.output_dir = folder / OUTPUT_SUBFOLDER
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.output_dir / STATE_FILENAME

        self.groups, self.unmatched = scan_folder(folder)
        if not self.groups:
            raise RuntimeError(
                "No files matched <subject>_ROI#_d#.tif naming."
            )

        self.group_keys = list(self.groups.keys())
        self.group_index = 0
        self.state = self.load_state()

        self.viewer = napari.Viewer(
            title="Longitudinal TPM Leakage QC",
            ndisplay=2,
            axis_labels=("z", "y", "x"),
        )
        self.viewer.scale_bar.visible = True
        self.viewer.scale_bar.position = "bottom_right"

        self.current_volumes: dict[str, np.ndarray] = {}
        self.current_profiles: dict[str, np.ndarray] = {}
        self.current_days: list[str] = []

        self.widget = self.build_widget()
        self.viewer.window.add_dock_widget(
            self.widget, area="right", name="Longitudinal QC"
        )

        self.load_group(0)

    def group_id(self, key: tuple[str, str]) -> str:
        return f"{key[0]}||{key[1]}"

    def load_state(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"WARNING: failed to load previous state: {exc}")
        return {"groups": {}}

    def ensure_group_state(self, key, days):
        gid = self.group_id(key)
        group = self.state.setdefault("groups", {}).setdefault(
            gid,
            {
                "subject": key[0],
                "roi": key[1],
                "reference_day": min(days, key=day_number),
                "timepoints": {},
                "common_reference_start": None,
                "common_reference_end": None,
            },
        )
        for day in days:
            group["timepoints"].setdefault(day, asdict(TimepointDecision()))
        return group

    def get_decisions(self) -> dict[str, TimepointDecision]:
        key = self.group_keys[self.group_index]
        group = self.ensure_group_state(key, self.current_days)
        return {
            day: decision_from_dict(group["timepoints"][day])
            for day in self.current_days
        }

    def set_decision(self, day: str, decision: TimepointDecision):
        key = self.group_keys[self.group_index]
        group = self.ensure_group_state(key, self.current_days)
        group["timepoints"][day] = asdict(decision)

    def save_state(self):
        self.state_path.write_text(
            json.dumps(self.state, indent=2), encoding="utf-8"
        )
        self.write_summary_csv()
        if hasattr(self, "log"):
            self.log_message("QC decisions saved.")

    # ------------------------------------------------------------------ GUI

    def build_widget(self) -> QWidget:
        root = QWidget()
        layout = QVBoxLayout(root)

        self.group_label = QLabel()
        self.group_label.setWordWrap(True)
        layout.addWidget(self.group_label)

        nav = QHBoxLayout()
        self.prev_button = QPushButton("Previous subject/ROI")
        self.next_button = QPushButton("Next subject/ROI")
        nav.addWidget(self.prev_button)
        nav.addWidget(self.next_button)
        layout.addLayout(nav)

        tp_box = QGroupBox("Current time point")
        tp_form = QFormLayout(tp_box)
        self.day_combo = QComboBox()
        self.current_z_label = QLabel("Z = 0")
        tp_form.addRow("Time point", self.day_combo)
        tp_form.addRow("Current slice", self.current_z_label)
        layout.addWidget(tp_box)

        range_box = QGroupBox("Leakage / valid Z selection")
        range_layout = QVBoxLayout(range_box)
        row1 = QHBoxLayout()
        self.set_first_button = QPushButton("Set first valid Z")
        self.set_last_button = QPushButton("Set last valid Z")
        row1.addWidget(self.set_first_button)
        row1.addWidget(self.set_last_button)
        range_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.toggle_bad_button = QPushButton("Toggle current slice bad")
        self.clear_bad_button = QPushButton("Clear bad slices")
        row2.addWidget(self.toggle_bad_button)
        row2.addWidget(self.clear_bad_button)
        range_layout.addLayout(row2)

        self.range_status = QLabel()
        self.range_status.setWordWrap(True)
        range_layout.addWidget(self.range_status)
        layout.addWidget(range_box)

        offset_box = QGroupBox("Z alignment")
        offset_form = QFormLayout(offset_box)
        self.offset_spin = QSpinBox()
        self.offset_spin.setRange(-200, 200)
        self.offset_spin.setSuffix(" slices")
        self.estimate_offsets_button = QPushButton("Estimate all Z offsets")
        offset_form.addRow("Offset to reference", self.offset_spin)
        offset_form.addRow(self.estimate_offsets_button)
        layout.addWidget(offset_box)

        common_box = QGroupBox("Common longitudinal volume")
        common_layout = QVBoxLayout(common_box)
        self.calculate_common_button = QPushButton("Calculate common Z volume")
        self.common_status = QLabel()
        self.common_status.setWordWrap(True)
        self.export_button = QPushButton("Export common-Z TIFFs")
        common_layout.addWidget(self.calculate_common_button)
        common_layout.addWidget(self.common_status)
        common_layout.addWidget(self.export_button)
        layout.addWidget(common_box)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(170)
        layout.addWidget(self.log)

        self.save_button = QPushButton("Save QC decisions")
        layout.addWidget(self.save_button)

        self.prev_button.clicked.connect(
            lambda: self.load_group(self.group_index - 1)
        )
        self.next_button.clicked.connect(
            lambda: self.load_group(self.group_index + 1)
        )
        self.day_combo.currentTextChanged.connect(self.refresh_controls)
        self.set_first_button.clicked.connect(self.set_first_valid)
        self.set_last_button.clicked.connect(self.set_last_valid)
        self.toggle_bad_button.clicked.connect(self.toggle_current_bad)
        self.clear_bad_button.clicked.connect(self.clear_bad_slices)
        self.offset_spin.valueChanged.connect(self.manual_offset_changed)
        self.estimate_offsets_button.clicked.connect(self.estimate_all_offsets)
        self.calculate_common_button.clicked.connect(self.calculate_common)
        self.export_button.clicked.connect(self.export_common)
        self.save_button.clicked.connect(self.save_state)

        try:
            self.viewer.dims.events.current_step.connect(
                lambda event=None: self.refresh_controls()
            )
        except Exception:
            pass

        return root

    def log_message(self, text: str):
        print(text)
        self.log.append(text)

    def current_z(self) -> int:
        try:
            return int(round(self.viewer.dims.current_step[0]))
        except Exception:
            return 0

    def current_day(self) -> str:
        return self.day_combo.currentText()

    # -------------------------------------------------------------- display

    def load_group(self, index: int):
        if index < 0 or index >= len(self.group_keys):
            return

        if self.current_days:
            self.save_state()

        self.group_index = index
        key = self.group_keys[index]
        subject, roi = key
        day_paths = self.groups[key]
        days = sorted(day_paths.keys(), key=day_number)
        self.current_days = days
        self.ensure_group_state(key, days)

        self.viewer.layers.clear()
        self.current_volumes.clear()
        self.current_profiles.clear()

        x_offset_px = 0
        for day in days:
            path = day_paths[day]
            self.log_message(f"Loading {day.upper()}: {path.name}")
            vol = load_selected_volume(path)
            self.current_volumes[day] = vol
            self.current_profiles[day] = z_structure_profile(vol)
            lo, hi = robust_contrast_limits(vol)

            self.viewer.add_image(
                vol,
                name=f"{day.upper()} | {path.name}",
                colormap="gray",
                contrast_limits=(lo, hi),
                scale=INPUT_SPACING_ZYX_UM,
                translate=(
                    0.0,
                    0.0,
                    x_offset_px * INPUT_SPACING_ZYX_UM[2],
                ),
                blending="opaque",
            )
            x_offset_px += vol.shape[2] + DISPLAY_GAP_PIXELS

        self.group_label.setText(
            f"{index + 1}/{len(self.group_keys)}   Subject: {subject}   "
            f"ROI: {roi}   Time points: "
            + ", ".join(d.upper() for d in days)
        )

        self.day_combo.blockSignals(True)
        self.day_combo.clear()
        self.day_combo.addItems(days)
        self.day_combo.blockSignals(False)

        ref_day = min(days, key=day_number)
        decisions = self.get_decisions()
        ref = decisions[ref_day]
        ref.z_offset_to_reference = 0
        ref.offset_source = "reference"
        ref.offset_score = 1.0
        self.set_decision(ref_day, ref)

        self.viewer.reset_view()
        try:
            self.viewer.dims.set_current_step(0, 0)
        except Exception:
            pass

        self.refresh_controls()
        self.calculate_common(silent=True)

    # -------------------------------------------------------------- marking

    def get_current_decision(self) -> TimepointDecision:
        return self.get_decisions()[self.current_day()]

    def set_first_valid(self):
        day = self.current_day()
        if not day:
            return
        z = self.current_z()
        d = self.get_current_decision()
        d.first_valid_z = z
        if d.last_valid_z is not None and d.last_valid_z < z:
            d.last_valid_z = z
        self.set_decision(day, d)
        self.refresh_controls()
        self.calculate_common(silent=True)

    def set_last_valid(self):
        day = self.current_day()
        if not day:
            return
        z = self.current_z()
        d = self.get_current_decision()
        d.last_valid_z = z
        if d.first_valid_z is not None and d.first_valid_z > z:
            d.first_valid_z = z
        self.set_decision(day, d)
        self.refresh_controls()
        self.calculate_common(silent=True)

    def toggle_current_bad(self):
        day = self.current_day()
        if not day:
            return
        z = self.current_z()
        d = self.get_current_decision()
        bad = set(d.excluded_slices)
        if z in bad:
            bad.remove(z)
            self.log_message(f"{day.upper()}: Z={z} restored.")
        else:
            bad.add(z)
            self.log_message(f"{day.upper()}: Z={z} marked bad.")
        d.excluded_slices = sorted(int(v) for v in bad)
        self.set_decision(day, d)
        self.refresh_controls()
        self.calculate_common(silent=True)

    def clear_bad_slices(self):
        day = self.current_day()
        if not day:
            return
        d = self.get_current_decision()
        d.excluded_slices = []
        self.set_decision(day, d)
        self.refresh_controls()
        self.calculate_common(silent=True)

    def manual_offset_changed(self, value: int):
        day = self.current_day()
        if not day:
            return
        ref_day = min(self.current_days, key=day_number)
        if day == ref_day:
            if value != 0:
                self.offset_spin.blockSignals(True)
                self.offset_spin.setValue(0)
                self.offset_spin.blockSignals(False)
            return

        d = self.get_current_decision()
        if int(value) != d.z_offset_to_reference:
            d.z_offset_to_reference = int(value)
            d.offset_source = "manual"
            d.offset_score = None
            self.set_decision(day, d)
            self.calculate_common(silent=True)
            self.refresh_controls()

    def refresh_controls(self):
        self.current_z_label.setText(f"Z = {self.current_z()}")
        day = self.current_day()
        if not day or day not in self.current_volumes:
            return

        d = self.get_current_decision()
        nz = self.current_volumes[day].shape[0]
        first = "unset" if d.first_valid_z is None else str(d.first_valid_z)
        last = "unset" if d.last_valid_z is None else str(d.last_valid_z)
        self.range_status.setText(
            f"{day.upper()}: first valid={first}, last valid={last}, "
            f"bad slices={len(d.excluded_slices)}, total Z={nz}"
        )

        self.offset_spin.blockSignals(True)
        self.offset_spin.setValue(int(d.z_offset_to_reference))
        self.offset_spin.blockSignals(False)

        if self.current_z() in set(d.excluded_slices):
            self.toggle_bad_button.setText("Restore current slice")
        else:
            self.toggle_bad_button.setText("Toggle current slice bad")

    # -------------------------------------------------------------- offsets

    def estimate_all_offsets(self):
        ref_day = min(self.current_days, key=day_number)
        decisions = self.get_decisions()
        ref_profile = self.current_profiles[ref_day]
        ref_valid = valid_slice_mask(len(ref_profile), decisions[ref_day])

        ref = decisions[ref_day]
        ref.z_offset_to_reference = 0
        ref.offset_source = "reference"
        ref.offset_score = 1.0
        self.set_decision(ref_day, ref)

        for day in self.current_days:
            if day == ref_day:
                continue
            profile = self.current_profiles[day]
            target_valid = valid_slice_mask(len(profile), decisions[day])
            offset, score = estimate_offset_to_reference(
                ref_profile,
                profile,
                ref_valid,
                target_valid,
                MAX_AUTO_Z_SHIFT_SLICES,
            )
            d = decisions[day]
            d.z_offset_to_reference = offset
            d.offset_source = "automatic"
            d.offset_score = score if np.isfinite(score) else None
            self.set_decision(day, d)
            score_text = f"{score:.3f}" if np.isfinite(score) else "n/a"
            self.log_message(
                f"{day.upper()} -> {ref_day.upper()}: "
                f"offset={offset:+d} slices, correlation={score_text}"
            )

        self.calculate_common(silent=True)
        self.refresh_controls()
        self.save_state()

    # -------------------------------------------------------------- common Z

    def calculate_common(self, silent: bool = False):
        if not self.current_volumes:
            return None
        decisions = self.get_decisions()
        interval = common_reference_interval(self.current_volumes, decisions)
        key = self.group_keys[self.group_index]
        group = self.ensure_group_state(key, self.current_days)

        if interval is None:
            group["common_reference_start"] = None
            group["common_reference_end"] = None
            self.common_status.setText(
                "No continuous Z interval is valid in every time point."
            )
            return None

        start, end = interval
        group["common_reference_start"] = start
        group["common_reference_end"] = end

        lines = [
            f"Common reference Z: {start}-{end} ({end - start + 1} slices)"
        ]
        for day in self.current_days:
            d = decisions[day]
            local_start = start - d.z_offset_to_reference
            local_end = end - d.z_offset_to_reference
            lines.append(
                f"{day.upper()}: local Z {local_start}-{local_end}, "
                f"offset {d.z_offset_to_reference:+d}"
            )
        self.common_status.setText("\n".join(lines))
        if not silent:
            self.log_message(lines[0])
        return interval

    # -------------------------------------------------------------- export

    def export_common(self):
        interval = self.calculate_common(silent=False)
        if interval is None:
            QMessageBox.warning(
                self.widget,
                "No common interval",
                "Define valid ranges and Z offsets first.",
            )
            return

        start, end = interval
        key = self.group_keys[self.group_index]
        subject, roi = key
        decisions = self.get_decisions()
        group_out = self.output_dir / f"{subject}_{roi}"
        group_out.mkdir(parents=True, exist_ok=True)

        for day in self.current_days:
            d = decisions[day]
            local_start = int(start - d.z_offset_to_reference)
            local_end = int(end - d.z_offset_to_reference)
            vol = self.current_volumes[day]
            if local_start < 0 or local_end >= vol.shape[0]:
                raise RuntimeError(
                    f"Invalid export range for {day}: "
                    f"{local_start}-{local_end}, nz={vol.shape[0]}"
                )

            cropped = np.asarray(vol[local_start : local_end + 1])
            src = self.groups[key][day]
            out_path = group_out / f"{src.stem}_QC_commonZ.tif"

            tifffile.imwrite(
                out_path,
                cropped,
                imagej=True,
                bigtiff=bool(cropped.nbytes > 3_500_000_000),
                resolution=(
                    1.0 / INPUT_SPACING_ZYX_UM[2],
                    1.0 / INPUT_SPACING_ZYX_UM[1],
                ),
                metadata={
                    "axes": "ZYX",
                    "spacing": float(INPUT_SPACING_ZYX_UM[0]),
                    "unit": "um",
                },
            )
            self.log_message(
                f"Exported {day.upper()}: {out_path.name}, "
                f"local Z {local_start}-{local_end}"
            )

        self.save_state()
        QMessageBox.information(
            self.widget,
            "Export complete",
            f"Saved to:\n{group_out}",
        )

    # -------------------------------------------------------------- summary

    def write_summary_csv(self):
        rows = []
        for key in self.group_keys:
            gid = self.group_id(key)
            group = self.state.get("groups", {}).get(gid)
            if not group:
                continue

            cs = group.get("common_reference_start")
            ce = group.get("common_reference_end")

            for day, values in group.get("timepoints", {}).items():
                d = decision_from_dict(values)
                local_start = None if cs is None else int(cs - d.z_offset_to_reference)
                local_end = None if ce is None else int(ce - d.z_offset_to_reference)
                rows.append(
                    {
                        "subject": group["subject"],
                        "roi": group["roi"],
                        "timepoint": day,
                        "reference_day": group.get("reference_day"),
                        "first_valid_z": d.first_valid_z,
                        "last_valid_z": d.last_valid_z,
                        "excluded_slices": ",".join(
                            str(v) for v in sorted(d.excluded_slices)
                        ),
                        "excluded_slice_count": len(d.excluded_slices),
                        "z_offset_to_reference": d.z_offset_to_reference,
                        "offset_source": d.offset_source,
                        "offset_score": d.offset_score,
                        "common_reference_start": cs,
                        "common_reference_end": ce,
                        "common_local_start": local_start,
                        "common_local_end": local_end,
                    }
                )

        if rows:
            pd.DataFrame(rows).to_csv(
                self.output_dir / SUMMARY_FILENAME, index=False
            )


def main():
    bootstrap = napari.Viewer(title="Select longitudinal TPM folder")
    folder = QFileDialog.getExistingDirectory(
        bootstrap.window._qt_window,
        "Select folder containing longitudinal TIFFs",
    )
    bootstrap.close()
    if not folder:
        raise SystemExit("No folder selected.")

    app = LongitudinalQC(Path(folder))

    if app.unmatched:
        app.log_message(
            f"{len(app.unmatched)} TIFF(s) did not match the filename parser."
        )
        for p in app.unmatched[:10]:
            app.log_message(f"Unmatched: {p.name}")

    print(
        "\nLONGITUDINAL TPM LEAKAGE QC\n"
        "1. Scroll Z to inspect all time points together.\n"
        "2. Choose a time point in the right panel.\n"
        "3. Set first and last acceptable Z.\n"
        "4. Mark isolated unusable slices if needed.\n"
        "5. Repeat for all time points.\n"
        "6. Estimate Z offsets, then inspect or adjust manually.\n"
        "7. Calculate the common Z interval.\n"
        "8. Export common-Z TIFFs.\n"
    )

    napari.run()


if __name__ == "__main__":
    main()
