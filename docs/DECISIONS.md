# Decisions: open ones need your input; closed ones are pre-specified

## Open

**D1. Storage.** NACC primary T1s need ~47 GB (gzip NIfTI), preprocessed volumes ~17 GB (float16), ADNI unknown
(the browser download alone is > 36 GB and growing). C: has 92 GB free and is shrinking.
Options: (a) an external/second drive for `data/` (preferred; change `configs/paths.yaml`); (b) delete NACC source T1s after
preprocessing (they can be re-fetched and re-verified with the recorded ETags/CRCs); (c) start with a smaller,
stratified random NACC subset (pre-specified sample size, documented).

**D2. ADNI collection.** The current IDA collection covers 406/658 of Liu's participants (test split 49/96).
Exact reproduction of Liu's ADNI splits needs the other T1 series descriptions (see gap report A4).
Alternative: define our own participant-level ADNI split from what is downloaded (adapted reproduction).

**D3. Preprocessing route.** Faithful: Clinica `t1-volume` (SPM12 Unified Segmentation) under WSL2/Docker with SPM12
standalone + MATLAB Runtime: substantial setup, ~7 min/scan in the paper, so ≈ 8 days CPU for ~6,600 scans
unless parallelised. Adapted: SimpleITK/ANTs N4 + affine/SyN to MNI152 on the identical 121×145×121 1.5 mm grid, much faster,
but results are then an *adapted* reproduction.

**D4. NACC AD definition.** Pre-specified: dementia + AD primary + CDR ≤ 1 (= "mild"). Liu's released NACC table includes
CDR 2–3 AD scans, so their effective definition was any severity. We will report both; tell us if you want
any-severity as the primary definition instead.

**D5. Visual QC protocol.** Proposed: every selected NACC/ADNI T1 viewed as a 3-plane contact sheet, pass/fail with a reason,
recorded in `review/*_visual_qc_decisions.csv`. A second rater on a 10% sample, with kappa reported.

## Closed (pre-specified; change only with a written reason)

* Diagnosis window ±183 days, closest visit; equidistant visits with different labels → excluded and queued;
  sensitivity ±90 / ±365 days.
* Age ≥ 55 at the matched visit.
* Primary NACC analysis set: earliest eligible scan per participant (independent observations). Secondary: all eligible scans,
  participant-cluster bootstrap.
* NACC is never used for training, model selection, threshold choice, temperature fitting or preprocessing parameters.
* Archives whose file name embeds a NACCID different from the metadata row are excluded (49 rows, 1 eligible).
* One T1 series per session: 3D non-contrast T1 by sidecar rules, passes integrity; tie-break smallest max voxel size,
  then most voxels, then path order.
