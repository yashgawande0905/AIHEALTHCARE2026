# Pre-specified analysis plan (frozen before NACC evaluation)

Frozen: 2026-11-04, before any model has produced a prediction on a NACC scan. The SHA-256 of this file is recorded
in `outputs/manifests/analysis_plan_freeze.json`; any later change must be listed under "Amendments" with a reason.

## Question
How well does a 3D CNN trained on ADNI T1-weighted MRI (Liu et al. 2022 architecture and training recipe) keep its
discrimination, calibration and uncertainty-based error detection when applied unchanged to NACC, an independent
multi-site cohort?

## Data (fixed)
* Source cohort ADNI: 5,143 preprocessed scans, 1,209 participants, DXSUM labels (CN / MCI / AD, closest exam within
  ±183 days); participant-level split train 3,696 / validation 725 / test 722 scans (0 participants in two splits).
* External cohort NACC: primary set = earliest eligible scan per participant with an automatically verified 3D T1
  (3,233 participants: CN 2,003 / MCI 797 / AD 433). UDS labels: CN = NACCUDSD 1; MCI = NACCUDSD 3;
  AD = NACCUDSD 4 with NACCALZP 1 and CDRGLOB ≤ 1; closest visit within ±183 days; age ≥ 55.
* NACC is used only for evaluation: never for training, model selection, early stopping, temperature fitting or
  threshold choice.

## Models (fixed)
* Liu CNN, "adapted" configuration (batch 2 × gradient accumulation 2, AMP), SGD lr 0.01, momentum 0 (as the released
  code), 60 epochs; checkpoint = lowest ADNI validation loss.
* Seeds 168, 169 (170 if time allows). Primary model: seed 168. Ensemble: mean of the seeds' softmax outputs.

## Endpoints
Primary (each reported for ADNI test and NACC, with the NACC − ADNI difference):
1. Discrimination: macro one-vs-rest AUC (3 classes); balanced accuracy.
2. Calibration: ECE (15 equal-width bins, top-label) after temperature scaling fitted on ADNI validation only.
3. Selective prediction: AURC with predictive entropy as the confidence score.

Secondary: accuracy, macro-F1, per-class OvR AUC, Brier score, NLL, ECE before temperature scaling, equal-mass ECE,
class-wise ECE, error-detection AUROC/AUPRC (entropy, MSP, TTA mutual information over 8 random 96³ crops),
selective accuracy at 80% and 90% coverage, confusion matrices, ensemble vs single model.

Failure analysis (exploratory, labelled as such): error rates by NACC subgroup (age band, sex, scanner manufacturer,
field strength where recorded), and by diagnosis-to-scan interval.

## Statistics
* 95% CIs by participant-level bootstrap (2,000 resamples).
* ADNI-test vs NACC differences: independent bootstrap of each cohort; a difference is called significant when its
  95% CI excludes 0. No other hypothesis tests on the primary endpoints; secondary and failure analyses are
  descriptive.
* Seed variability reported as mean ± SD across seeds alongside the seed-168 results.

## Not allowed after unblinding
Changing labels, exclusions, checkpoints, temperature, bins or endpoints on the basis of NACC results. Any such
analysis is reported separately as post hoc.

## Amendments
(none)
