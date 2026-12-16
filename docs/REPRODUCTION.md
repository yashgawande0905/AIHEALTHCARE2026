# Liu et al. (2022): reported methods, public code, and our implementation

Sources: Scientific Reports 12:17106 (local PDF; marked "corrected publication 2023", correction text not yet
reviewed) and `NYUMedML/CNN_design_for_AD` at commit `603d0a2` (snapshot in `third_party/`, AGPL-3.0).
Supplementary Tables S0/S1 (acquisition, labelling criteria) were **not** available locally and still need reading.

Legend: **P** = paper text, **C** = public code, **O** = ours.

| Aspect | Reported (P) / released (C) | Ours | Status |
|---|---|---|---|
| ADNI labels | P: `DXCURREN` from the diagnosis summary for each scan visit; C: split TSVs carry a per-session diagnosis | Use C's per-session labels for Liu's participants; for other ADNI participants derive from DXSUM with the same rule | Blocked: needs ADNI tables |
| ADNI split | P: random by subject, 463/99/90 people, 1,939/383/297 scans. C TSVs: 463/99/**96** people, 1,939/389/380 rows | Reuse C's participant lists exactly (participant-level by construction) | Ready when ADNI arrives |
| NACC cohort | P: age ≥ 55, T1 without contrast, diagnosis at the closest visit within ±6 months. Counts are internally inconsistent: "1,522 individuals (1,281 CN, 322 MCI, 422 AD)" sums to 2,025, which are scans; text also says 2,045 MRIs. C: 2,045 scans / 1,522 people, AD 442 | ±183 d closest visit, age ≥ 55 at matched visit, `MRIT1`/`NACCNIFT` pre-filters, sidecar-verified 3D non-contrast T1 | Implemented |
| NACC "mild AD" | P: "mild Alzheimer's disease dementia". C's NACC table contains AD scans with CDR 2–3 | AD = dementia **and** AD primary etiology **and** CDR-global ≤ 1 (pre-specified); any-severity as sensitivity | Deviation (D4) |
| Label agreement with C | n/a | Where the same scan can be identified (same participant **and** file name; n = 209, 199 labelled by both): **98.99%** agreement; 10 Liu "AD" scans have CDR > 1 | Measured |
| File-name identity | n/a | `NACCMRFI` names are **re-used across NACC freezes**: only 13% of Liu's file names point to the same participant today, so scans cannot be matched by file name alone | Finding |
| Preprocessing | P: Clinica `t1-volume` step A, SPM Unified Segmentation, bias correction, MNI, 121×145×121 @ 1.5 mm. C README: build the template from the training set first (DARTEL group template) | Faithful route needs Clinica + SPM12 (Linux/macOS or WSL2/Docker). Adapted route: N4 + registration to MNI152, resampled to the same 121×145×121 1.5 mm grid | Decision D3 |
| Intensity | C: NaN → 0, per-volume min-max | Same | Implemented |
| Augmentation | P: Gaussian blur σ ∈ [0, 1.5]; C: σ ~ U(0, 1.0), truncate 8; random 96³ crop; eval: centre crop | Follow C (code is what produced the released model); P value noted | Implemented |
| Architecture | P: 3D CNN, InstanceNorm, ReLU, max-pool, wide, small first kernel. C: see `src/models/liu_baseline.py`; note the `pool2_s1` replacement quirk that sets the true layer order | Exact port, same module names; ~89 M parameters at expansion 8 | Implemented, shape-tested in code; **test not executed** (torch import blocked) |
| Age input | C config `use_age: False`; README's released best model "with widening factor 8 and adding age" | Off by default; available for an ablation | Implemented |
| Optimiser | P: SGD momentum 0.9, lr 0.01, batch 4, 60 epochs (grid search). C: same lr/batch; `MultiStepLR([20,50])` created but **never stepped** → constant lr; config `epochs: 200` | SGD **momentum 0** (as the released `config.yaml`: optimizer `par` sets only lr and weight_decay, so torch's default momentum 0 applies), constant lr 0.01, 60 epochs. With the paper's momentum 0.9 training diverged to NaN within one epoch (loss 1 → 6e4 in 40 steps, fp32 and AMP alike; `outputs/runs/FAILED_momentum0.9_adni_adapted_seed168`) | Implemented; paper/code discrepancy reported |
| Model selection | P/C: lowest validation loss | Same | Implemented |
| Seed | C: 168 | 168 (+169, 170 for ensembles) | Implemented |
| Metrics | P: one-vs-rest AUC per class, micro/macro AUC; 100-bootstrap 95% CIs (very narrow CIs suggest model-retraining or scan-level bootstrap, not participant-level) | Same AUCs plus balanced accuracy, macro-F1, sensitivity/specificity, PR-AUC; **participant-level** bootstrap, 2,000 resamples | Implemented + unit-tested |
| Hardware | P: 2 × V100 32 GB | RTX 3050 6 GB: adapted config uses batch 2 × grad-accumulation 2 (effective 4) and AMP | Adapted; to be measured by smoke test |

## Configurations

* **Faithful** (`configs/experiment.yaml: faithful`): everything above as in the code, batch 4, fp32.
  May not fit in 6 GB; if it does not, that is recorded and only *adapted* results are reported.
* **Adapted**: identical except batch 2 × accumulation 2 and mixed precision. Gradient accumulation with
  InstanceNorm is mathematically equivalent to batch 4 (no batch statistics); AMP can change numerics slightly.

## Additions that are ours (not in Liu et al.)

Calibration (Brier, NLL, equal-width and equal-mass ECE, class-wise ECE, reliability diagrams), temperature scaling fitted on
ADNI validation only, uncertainty (MSP, entropy, crop-TTA and seed-ensemble mutual information), selective prediction
(risk-coverage, AURC, selective accuracy at fixed coverages), error-detection AUROC/AUPRC, and ADNI-vs-NACC differences with
participant-level bootstrap CIs.
