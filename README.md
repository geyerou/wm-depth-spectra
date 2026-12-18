# White matter depth and BOLD spectra

Core analysis code for *Age differences in white matter BOLD spectra vary with anatomical depth*.

The analysis measures relative depth along streamlines of a Laplace field between the lateral ventricles and the cortical grey–white matter boundary. These paths follow tissue geometry and do not trace axons. We use this coordinate to estimate how low-frequency BOLD power and the distribution of power across frequencies vary with age and depth.

| Manuscript | Computation | Entry points |
| --- | --- | --- |
| Fig. 1 | Laplace field, streamline lengths, fractional volume mapping and measured spectra | [depth.py](src/depth.py), [kernels.c](src/kernels.c), [profiles.py](src/profiles.py) |
| Figs. 2–4, Tables 2, S1 and S2 | Voxel spectra, global age-by-depth tests, fitted curves and age contrasts | [spectra.py](src/spectra.py), [interaction.py](src/interaction.py), [curves.R](src/curves.R), [intervals.py](src/intervals.py) |
| Fig. 4d, Fig. S9 and Table S4 | Candidate peaks, threshold calibration and session agreement | [peaks.py](src/peaks.py), [repeatability.py](src/repeatability.py) |
| Fig. 5, Tables 2, S3 and S5 | T1w/T2w profiles, partial correlations and age moderation | [profiles.py](src/profiles.py), [associations.py](src/associations.py), [moderation.py](src/moderation.py) |
| Supplementary Fig. S13 | Haemodynamic filtering of aperiodic inputs, spectral predictions and parameter sensitivity | [hrf.py](src/hrf.py), [s13.py](src/s13.py) |

[analyse.py](src/analyse.py) runs the group analyses. This release starts with quality-controlled HCP images and participant selection. It covers the primary models and selected reported sensitivity analyses. Cohort assembly, individual image review, the separate ComBat-GAM comparison, additional robustness analyses and figure layout are outside its scope.

## Environment

Use Python 3.12, R with `mgcv` and a C compiler. The reference environment used R 4.6.1, mgcv 1.9-4 and Zig 0.14.1 on 64-bit Windows. Run commands from the repository root in an activated Python environment. Keep Python assertions enabled.

```sh
python -m pip install -r requirements.txt
Rscript --vanilla -e "library(mgcv)"
zig cc -O3 -ffp-contract=off -fno-fast-math -shared -o src/kernels.dll src/kernels.c
```

On Linux use `cc -O3 -fPIC -shared -ffp-contract=off -fno-fast-math src/kernels.c -lm -o src/kernels.so`. On macOS use `cc -O3 -dynamiclib -ffp-contract=off -fno-fast-math src/kernels.c -o src/kernels.dylib`. The compiled library is only needed for image processing.

## Participant profiles

Obtain the HCP Development, Young Adult and Aging data through the appropriate access procedures. No images, participant lists, individual ages or derived profiles are distributed here. Keep input files, manifests and the entire output directory in approved storage. The `work` directory contains participant-level design matrices and measurements.

Run [profiles.py](src/profiles.py) once per participant. The example uses relative paths for an HCP-D or HCP-A participant. Replace the four scan filenames with the corresponding unfiltered resting-state volumes.

```sh
python src/profiles.py \
  --labels T1w/wmparc.nii.gz \
  --warp MNINonLinear/xfms/acpc_dc2standard.nii.gz \
  --anatomy T1w/T1w_acpc_dc_restore.nii.gz T1w/T2w_acpc_dc_restore.nii.gz T1w/BiasField_acpc_dc.nii.gz \
  --tr 0.80 \
  --scans REST1_AP.nii.gz REST1_PA.nii.gz REST2_AP.nii.gz REST2_PA.nii.gz \
  --peaks --out private/profiles/example.npz
```

- Use the native isotropic label grid, matched structural images and the HCP FNIRT displacement field on the 91 × 109 × 91 functional grid at 2 mm. The C projection assumes the HCP grid orientation and shared origin.
- For HCP-Y use `--tr 0.72` and the order REST1_LR, REST1_RL, REST2_LR, REST2_RL. The central 360 seconds give 500 frames for HCP-Y and 450 frames for HCP-D and HCP-A.
- Supply `--anatomy` for the main sample and `--peaks` for the earlier sample. Use both switches for participants common to both samples. For the participant excluded at structural review, use only `--peaks`.

The main analysis requires at least 80% white matter and a mean signal of at least 10% of the scan-specific white matter median in all four scans. The main grid has 98 bins spanning depths 0.02–1.00. A voxel can contribute to several bins. The separate peak analysis uses six full depth intervals before applying the relative signal threshold. Session agreement uses both 10% and 20% thresholds.

## Group analyses

Prepare one local CSV per sample with one row per participant. Profile paths are relative to the CSV. Preserve the original participant order to reproduce seeded bootstrap draws.

| CSV | Header | HCP-D / HCP-Y / HCP-A |
| --- | --- | --- |
| Main | `profile,cohort,age,sex,fd1,fd2,fd3,fd4` | 177 / 168 / 532 |
| Peaks and agreement | `profile,cohort` | 177 / 168 / 533 |

Use cohort codes `HCPD`, `HCPY`, `HCPA`, age in years, sex coded 0 for female and 1 for male, and mean framewise displacement in mm for each 360-second window in scan order. The counts are fixed to the study samples. Choose a fresh output directory for each command.

```sh
python src/analyse.py private/main.csv results/main
python src/analyse.py private/peaks.csv results/peaks --peaks
```

Pass `--rscript` with the path to the Rscript executable if it is outside the search path. To reproduce the detector cutoffs and the single-scan null detection rates in Table S4 without participant data, run `python src/peaks.py`.

## Supplementary Fig. S13

The simulation passes two independent inputs through a regional haemodynamic response function (HRF) composed of three gamma functions. For frequency `f` in Hz the expected power density is `N + |H(f)|² [A + B exp(−τ|f|)]`. The broadband input A and the low-frequency input B share the same filter. N is an unfiltered background.

For panels a–c, run the following command without participant data. It writes the normalised input spectra, HRFs and power gains using the parameter values reported in the figure.

```sh
python src/s13.py results/s13-curves
```

For all panels, use the main manifest in its original order. Rebuild older main profiles with the current [profiles.py](src/profiles.py) and `--anatomy` in a new private directory. The additional `log_mt_low` field stores the regional mean log spectra for the first 11 multitaper bins. These values cannot be recovered by taking the log of mean power.

```sh
python src/s13.py results/s13 --manifest private/main.csv
```

Within each of nine cohort and age groups, the script pairs participants by age and splits each pair between fitting and evaluation. For each target group it selects the HRF shape and τ using the other eight fitting groups. It then estimates regional weights from the target fitting group, excluding 45–75 mHz and two neighbouring bins on either side. The evaluation data are used for comparison only.

| Panels | Local output |
| --- | --- |
| a–c | `inputs.csv`, `hrfs.csv`, `gain.csv` |
| d | `spectra.csv` contains centred log spectra and log residuals averaged equally across the nine groups. |
| e | `sensitivity.csv` gives the mean and range of changes across groups after varying one parameter in inner white matter. |
| f | `contrasts.csv` gives inner minus outer differences in power (%²), median frequency (mHz) and mean log residual. Middle excess is the middle median frequency minus the higher of the two endpoint values. |

These exploratory comparisons use unadjusted groups. The perturbations illustrate model sensitivity and do not estimate physiological changes with age. Keep all derived outputs in approved storage.

## Reading the outputs

| Output | Interpretation |
| --- | --- |
| `spectra.csv` | Mean Welch and multitaper spectra in %²/Hz, with a separate mean log spectrum for background fitting. Frequency is in Hz. |
| `tests.csv`, `sensitivity.csv` | Global fixed-basis interaction tests and the ten specifications in Table S2. Sensitivity P values are nominal. |
| `functional/gam_regions.csv`, `functional/periods.csv` | Conditional GAMM estimates and exploratory age contrasts. Annual estimates and interval limits are multiplied by ten for per-decade reporting. `NetDifference` covers the entire interval. |
| `structural/gam_regions.csv`, `structural/contrasts.csv` | Geometric mean T1w/T2w and inner relative to outer differences. Changes in the relative difference are in percentage points. |
| `gap.csv`, `depth_correlations.csv` | Partial correlations of signed differences in log T1w/T2w and functional measures, and associations at matched depths. |
| `moderation.csv`, `depth_moderation.csv` | Cohort and joint age moderation tests, including simultaneous adjustment across 686 depth–measure combinations. |
| `peaks.csv`, `repeatability.csv` | Detection proportions by sixth, conditional peak parameters and session ICCs. The pooled voxel–scan count for single-scan detections is printed separately. |

The signed contrast is the inner mean minus the outer mean. An increase in this contrast can narrow an initially negative gap. Median frequency is stored in Hz and low-frequency fraction as a proportion. The seven functional measures include PerAF, which contributes to multiplicity correction. The 210 interval comparisons account for seven measures, six regional summaries and five age intervals. These intervals were selected after inspecting the fitted cross-sectional curves.

The global test and the smooth curves use separate models. Both use 1,999 participant resamples stratified by cohort. The GAMM bootstrap conditions on the fitted smoothing penalties. Session ICC intervals use 2,000 resamples.
