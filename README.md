# Longitudinal TPM vascular registration and deformation analysis

This repository contains the final code used to register longitudinal vascular images and analyse vascular displacement and deformation in a cranial-window imaging study.

**The input to this method is 3D two-photon microscopy (TPM) vascular images segmented using ilastik.** Export the ilastik segmentations as TIFF stacks with label **1 = vessel** and **2 = background**. Segmentation is performed in ilastik before using the registration method; training an ilastik classifier is outside this repository.

## Repository contents

- `final_used_codes/`: the 11 original Python scripts and the registration-review notebook, preserved byte for byte with their original filenames.
- `analysis/`: the current downstream analysis and Figure 5 workflow, with only its required helper scripts and saved analysis dependency list. The `revision_v3` name and helper locations are retained because the scripts use these relative paths.

Earlier figure revisions, manuscript-editing utilities, duplicate code collections, and bundled third-party libraries are omitted. Image data, trained classifiers, numerical source tables, and generated results are external to this code repository.

## What we did

1. Prepared TPM image stacks with appropriate physical voxel spacing. The optional `01_anisometric_to_isometric_tiffs_normalized_batch.py` script resamples and normalizes image stacks before segmentation when needed. Use acquisition-specific spacing; do not assume the example spacing fits other datasets.
2. Segmented the vascular structures in ilastik and exported labelled 3D TIFF stacks.
3. Cleaned the segmentations using `02_clean_ilastik_vessel_segmentations.py`: small-scale closing, filling small enclosed holes, and removal of small disconnected components. It exports cleaned labels and quality-control images/reports.
4. Converted vessel masks to distance fields and performed rigid followed by nonrigid registration using `03_distance_field_vessel_registration.py`. Rigid alignment corrects global repositioning; residual nonrigid displacement describes the remaining local deformation.
5. Ran longitudinal comparisons with `04_batch_distance_field_longitudinal_registration.py`: baseline-to-later sessions and consecutive available sessions. Shared pairs are registered once. Subject, ROI, and session labels must be identifiable in the file or folder names, for example `Mouse05/ROI_2/D1_segmented.tif`.
6. Reviewed registration quality using `05_Cranial_Window_Registration_Review.ipynb` and the interactive `06_...py` viewer. Analysed displacement, overlap, Jacobian determinants, and regional deformation using `07_longitudinal_deformation_statistics.py`, `jacobian_panels_C_D_analysis.py`, and the downstream analysis scripts.
7. Used the `00_...py` scripts for synthetic ground-truth validation, parameter and smoothing sweeps, and longitudinal leakage quality control. These are supporting evaluations rather than sequential preprocessing steps.

The analysed study comprised eight ROIs from five mice across four imaging sessions, giving 40 unique registrations. Cumulative comparisons were D1-D2, D1-D3, D1-D4; consecutive comparisons were D1-D2, D2-D3, D3-D4.

## Running the method

Use Python with NumPy, SciPy, tifffile, Matplotlib, pandas, and SimpleITK. Some scripts and the notebook/viewer need additional packages; consult their imports. Graphical file selection requires Tkinter and a desktop Python installation. The saved `analysis/requirements-analysis.txt` records the downstream environment (Python 3.10); it is not a complete registration/viewer environment.

From the repository root:

```bash
python -m pip install -r analysis/requirements-analysis.txt
python -m pip install SimpleITK
python final_used_codes/02_clean_ilastik_vessel_segmentations.py
python final_used_codes/04_batch_distance_field_longitudinal_registration.py
```

Keep the final scripts together so the batch controller can find `03_distance_field_vessel_registration.py`. Review the configuration blocks, physical spacing, input labels, output paths, and command-line options before running. The original code retains study-specific paths and defaults; configure these for your data. The commands above run cleanup and batch registration; the optional image preparation and ilastik segmentation precede them.

## Current downstream analysis

`analysis/workflow.py` is retained as an imported statistical helper for the current scripts. Its standalone entry point belongs to the historical workflow; use the current runner below for the included analysis. It is not a one-command pipeline from segmented images.

Populate `analysis/revision_v3/` with the study's saved analysis inputs before running:

- `roi_source.csv`, `statistical_results.csv`, `jacobian_histograms_roi.csv`;
- `T_roi_source.csv`, `T_histograms.csv`;
- `combined_figure_dice_roi_source.csv`, `combined_figure_dice_summary.csv`;
- `segmented_vessel_volume_source.csv`, `tracked_domain_volume_source.csv` for the volume supplement;
- `analysis_settings.json`, `input_manifest.csv`, and `recalculation_verification.csv`.

Set `input_manifest.csv` filepaths to the registration directories containing `summary.json`. Full recalculation additionally reads `combined_displacement_dx_um.tif`, `combined_displacement_dy_um.tif`, `combined_displacement_dz_um.tif`, and `vessel_support_mask.tif`. These inputs are not included. The runner assumes previously prepared study tables and cached histograms; it does not initialize them from new registrations.

```bash
python analysis/revision_v3/run_revision_v3.py plot
python analysis/revision_v3/run_revision_v3.py all
```

`plot` regenerates statistical tables, the main figure, the volume supplement, Results text, and verification outputs. `all` first recalculates Jacobian category measurements from saved fields and checks them against existing ROI mean Jacobians. Both modes write to the analysis folder. Main outputs are `figure5_main.png/.svg` and `supplement_volume.png/.svg`.

## Analysis interpretation

Residual displacement and combined displacement have distinct roles. Standard displacement measurements describe residual nonrigid motion; the current revision-v3 Jacobian recalculation uses the full combined vector field. Displacement components are physical XYZ quantities, while TIFF arrays use ZYX ordering.

For the current Jacobian analysis, displacement components are Gaussian-smoothed at sigma = 22 micrometres before calculating the determinant. Analysis uses finite positive Jacobians within vessel support and a one-voxel interior. Compression is J < 0.9694639801979065; expansion is J > 1.1318370819091796; intermediate values are labelled no detectable change. These retained limits came from an older scalar-Jacobian smoothing calibration, so their application here and nominal benchmark comparisons are exploratory.

The analysis reports Dice overlap, displacement, Jacobian distributions and categories, and T: direct D1-D4 displacement magnitude minus the root-sum-square of consecutive magnitudes evaluated at tracked corresponding locations. Negative T does not establish random motion. ROIs are nested within mice; ROI-level inference is exploratory, with mouse-level sensitivity analyses. Voxels are not independent biological replicates.

## Availability and reproduction

This is a curated archive of the code used, ready to upload as a GitHub folder. Code copies were checked against their source files using SHA-256. Full numerical reproduction has not been tested from this folder and requires the external inputs and configured local paths described above. No license has been assigned in this package; reuse terms remain to be specified by the authors/institution.
