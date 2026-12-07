from pathlib import Path
import pandas as pd,numpy as np,json
P=Path(__file__).resolve().parent
D=pd.read_csv(P/'roi_source.csv'); B=pd.read_csv(P/'figure5_benchmark_statistics.csv'); S=pd.read_csv(P/'styled_interval_statistics.csv'); E=pd.read_csv(P/'additional_statistical_results.csv'); C=pd.read_csv(P/'combined_figure_dice_summary.csv',index_col=0); M=pd.read_csv(P/'jacobian_mean_over_time.csv'); N=pd.read_csv(P/'no_detectable_change_annotation_source.csv'); T=pd.read_csv(P/'T_roi_source.csv'); J=pd.read_csv(P/'jacobian_distribution_qc.csv')
assert len(D)==40 and D.roi_id.nunique()==8 and D.mouse.nunique()==5
assert np.allclose(B[B.outcome.isin(['Compression','Total outside limits'])].p_holm,.0234375)
def disp(pair):
 q=D[D.comparison==pair].displacement_um_median.quantile([.25,.5,.75]); return f'{q.loc[.5]:.2f} µm (IQR {q.loc[.25]:.2f}–{q.loc[.75]:.2f})'
def dice(col): return f'{C.loc[.5,col]:.3f} (IQR {C.loc[.25,col]:.3f}–{C.loc[.75,col]:.3f})'
def seriesvals(series,outcome):
 pairs=['D1_to_D2','D1_to_D3','D1_to_D4'] if series=='Cumulative' else ['D1_to_D2','D2_to_D3','D3_to_D4']; return B[(B.group==series)&(B.outcome==outcome)].set_index('comparison').loc[pairs]
def percentage_list(series,outcome): return ', '.join(f'{v:.1f}%' for v in seriesvals(series,outcome).median_percent)
def meanJ(series): return ', '.join(f'{r.group_mean_J:.3f} ± {r.between_roi_SD:.3f}' for r in M[M.series==series].itertuples())
sel=J[J.roi_id=='window1_01753_14438__ROI_2'].set_index('comparison').mean_J
exp=seriesvals('Cumulative','Expansion').loc['D1_to_D4']; means=T.T_um_mean
text=f'''# Results

## Registration improved vascular overlap

Eight ROIs from five mice contributed all five unique session comparisons, yielding 40 registrations. Median Dice overlap increased from {dice('before')} before registration to {dice('rigid')} after rigid alignment and {dice('combined')} after combined rigid and nonrigid registration (Figure 5a). Group values were calculated after taking the median across comparisons within each ROI. Registration stage had a significant overall effect on Dice overlap (Friedman χ²(2) = 16.00, p = 0.000335), and all three paired stage comparisons remained significant after Holm correction (raw p = 0.00781; adjusted p = 0.0234). The five-mouse sensitivity analysis also detected an overall stage effect (p = 0.00674), although its paired comparisons were nonsignificant after correction (adjusted p = 0.1875).

## Residual displacement across imaging intervals

The median across ROI median residual displacement magnitudes was {disp('D1_to_D2')}, {disp('D1_to_D3')} and {disp('D1_to_D4')} for cumulative D1–D2, D1–D3 and D1–D4 comparisons, respectively (Figure 5b). Although cumulative displacement was numerically higher at later comparisons, no overall interval difference was detected (Friedman χ²(2) = 4.00, raw p = 0.135; Holm-adjusted p = 0.271). For consecutive comparisons, the D2–D3 and D3–D4 values were {disp('D2_to_D3')} and {disp('D3_to_D4')}, respectively; the D1–D2 value was shared with the cumulative series (Figure 5c). No overall difference was detected across the three consecutive intervals (χ²(2) = 0.00, adjusted p = 1.000).

All eight ROI median magnitudes were positive at every comparison (one-sided exact sign tests, raw p = 0.00391; Holm-adjusted p = 0.0195 for each unique comparison). These findings demonstrate positive estimated displacement magnitudes, but do not distinguish biological displacement from variability between independently acquired images.

## Jacobian distributions and mean values

The overlapping Jacobian distributions illustrated for window 1, ROI 2 were concentrated near J = 1, with descriptive differences in their shape and location (Figure 5d,f). In this selected ROI, cumulative mean Jacobians were {sel['D1_to_D2']:.3f}, {sel['D1_to_D3']:.3f} and {sel['D1_to_D4']:.3f} for D1–D2, D1–D3 and D1–D4, respectively. The consecutive D2–D3 distribution had a lower mean ({sel['D2_to_D3']:.3f}) than D1–D2 ({sel['D1_to_D2']:.3f}) and D3–D4 ({sel['D3_to_D4']:.3f}). These single-ROI distributions were descriptive and were not used as independent group-level tests.

Across all eight ROIs, the arithmetic means of the ROI mean Jacobians were {meanJ('Cumulative')} for the cumulative comparisons and {meanJ('Consecutive')} for the consecutive comparisons (mean ± between-ROI SD; Figure 5e,g). No overall interval difference was detected in either series (cumulative: raw Friedman p = 0.882, Holm-adjusted p = 0.882; consecutive: raw p = 0.417, adjusted p = 0.834). Mouse-level sensitivity analyses were also nonsignificant. Mean Jacobians near one coexisted with local values outside the category limits; these supported-region averages do not measure total tissue-volume change.

## Jacobian-derived deformation categories

Using the specified limits of J < 0.969464 for compression and J > 1.131837 for expansion, compression-classified percentages were larger than expansion-classified percentages at the group median (Figure 5h–m). Median compression percentages were {percentage_list('Cumulative','Compression')} for cumulative D1–D2, D1–D3 and D1–D4 comparisons, respectively, and {percentage_list('Consecutive','Compression')} for consecutive D1–D2, D2–D3 and D3–D4 comparisons. Median total outside-limit percentages were {percentage_list('Cumulative','Total outside limits')} in the cumulative series and {percentage_list('Consecutive','Total outside limits')} in the consecutive series. Compression exceeded the nominal 2.5% benchmark and total outside-limit percentages exceeded the nominal 5% benchmark at every interval (exact two-sided signed-rank tests, raw p = 0.00781; Holm-adjusted p = 0.0234 for each comparison). Holm correction spanned the three intervals separately within each outcome and cumulative/consecutive series.

The median percentages classified as no detectable change were {', '.join(f'{v:.1f}%' for v in N[N.series=='Cumulative'].median_no_detectable_change_percent)} for the cumulative comparisons and {', '.join(f'{v:.1f}%' for v in N[N.series=='Consecutive'].median_no_detectable_change_percent)} for the consecutive comparisons (Figure 5j,m). Across the five unique comparisons, median expansion percentages ranged from {B[B.outcome=='Expansion'].median_percent.min():.2f}% to {B[B.outcome=='Expansion'].median_percent.max():.2f}%. No expansion comparison was significantly above the nominal 2.5% benchmark. D1–D4 expansion was significantly below that benchmark (median {exp.median_percent:.2f}%, IQR {exp.q25_percent:.2f}–{exp.q75_percent:.2f}%; raw p = {exp.p_raw:.5f}; adjusted p = {exp.p_holm:.4f}); the remaining expansion benchmark comparisons were nonsignificant after correction.

No overall interval differences were detected for compression, expansion or total outside-limit percentages in either series (all raw Friedman p ≥ {S[S.outcome!='Displacement'].p_raw.min():.3f}; all adjusted p = 1.000). The no detectable change label denotes category membership rather than proof of zero biological change. Because the old category limits were retained from a calibration with a different smoothing order, their nominal benchmark comparisons were treated as exploratory.

## Displacement relative to the root-sum-square reference

The voxelwise T distributions showed negative tails, and mean T was negative in every ROI (Figure 5n,o). The arithmetic mean across ROI mean T values was {means.mean():.2f} ± {means.std(ddof=1):.2f} µm (between-ROI SD). Mean T differed from zero in the exploratory ROI-level analysis (two-sided exact signed-rank raw p = 0.00781; Holm-adjusted p = 0.0156, retaining correction across the mean and median T outcomes). Neither the five-mouse summary analysis nor the mouse-cluster sign-flip sensitivity reached the 0.05 threshold (raw p = 0.0625; adjusted p = 0.125 for each).

Negative mean T indicates that direct D1–D4 displacement magnitude was lower than the mapped root-sum-square reference from consecutive magnitudes, on average across valid voxels within each ROI. It does not establish random motion or directional persistence. This result remains exploratory because eight ROIs are nested within five mice and the reference comparison inherits uncertainty in spatial correspondence.
'''
(P/'figure5_main_results.md').write_text(text,encoding='utf-8'); (P/'figure5_main_results.txt').write_text(text,encoding='utf-8')
pd.DataFrame([dict(subsection='Registration',panels='a',sources='combined_figure_dice_summary.csv; additional_statistical_results.csv'),dict(subsection='Displacement',panels='b,c',sources='roi_source.csv; styled_interval_statistics.csv; statistical_results.csv'),dict(subsection='Jacobian distributions/means',panels='d-g',sources='selected_ROI_histograms.csv; jacobian_distribution_qc.csv; jacobian_mean_over_time.csv; additional_statistical_results.csv'),dict(subsection='Jacobian categories',panels='h-m',sources='figure5_benchmark_statistics.csv; no_detectable_change_annotation_source.csv; styled_interval_statistics.csv; analysis_settings.json'),dict(subsection='Root-sum-square comparison',panels='n,o',sources='T_roi_source.csv; T_histograms.csv; additional_statistical_results.csv')]).to_csv(P/'figure5_main_results_sources.csv',index=False)
print(text)
