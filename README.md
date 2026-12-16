# Cross-cohort generalization and reliability of a 3D CNN for Alzheimer's disease MRI (ADNI → NACC)

Code for training a 3D CNN (port of Liu et al., *Sci Rep* 2022, [NYUMedML/CNN_design_for_AD](https://github.com/NYUMedML/CNN_design_for_AD), commit `603d0a2`) on ADNI T1-weighted MRI and evaluating it, unchanged, on NACC for discrimination, calibration and selective prediction.

Authors: Yash Subodh Gawande, Ashish Patil, Srushti Sutar (Dept. of Mechanical Engineering) and Kalpana Pawase (Dept. of E&TC Engineering), MIT Academy of Engineering, Alandi, Pune.

## No data in this repository
ADNI and NACC images, clinical tables, participant/scan identifiers, per-participant predictions and trained weights are **not** included, as required by the ADNI and NACC data use agreements. Request access at [adni.loni.usc.edu](https://adni.loni.usc.edu) and [naccdata.org](https://naccdata.org). `results/` holds only aggregate metrics.

## Layout
| Path | Contents |
|---|---|
| `src/data/` | NACC/ADNI cohort construction, label linkage (±183 d), sequence QC, DICOM→NIfTI, preprocessing (N4 + affine to MNI152NLin2009cAsym, 121×145×121 @ 1.5 mm) |
| `src/models/liu_baseline.py` | 3D CNN port (instance norm, widening factor 8) |
| `src/training/` | training (AMP, gradient accumulation, resume) and evaluation (temperature scaling on ADNI validation, TTA) |
| `src/metrics/`, `src/reliability/` | AUC, balanced accuracy, ECE, Brier, NLL, entropy / mutual information, risk–coverage, AURC, participant-level bootstrap |
| `scripts/` | experiment manifest, cross-seed + ensemble analysis, figures, supervisors |
| `configs/` | `experiment.yaml` (faithful / adapted configs), `dataset.yaml`, `paths.example.yaml` |
| `docs/` | frozen analysis plan (+ SHA-256 in `analysis_plan_freeze.json`), reproduction notes, decisions |
| `tests/` | unit tests |

## Running
```bash
pip install -r requirements.txt            # PyTorch with CUDA installed separately
cp configs/paths.example.yaml configs/paths.yaml   # fill in your local paths
python -m src.data.nacc_cohort ; python -m src.data.adni_cohort
python -m src.data.preprocessing --cohort adni ; python -m src.data.preprocessing --cohort nacc
python scripts/build_experiment_manifest.py
python -m src.training.train --config adapted --manifest outputs/manifests/experiment_manifest.csv --out outputs/runs/adni_adapted_seed168 --seed 168
python -m src.training.evaluate --run outputs/runs/adni_adapted_seed168 --manifest outputs/manifests/experiment_manifest.csv
python scripts/cross_seed_analysis.py --runs outputs/runs/adni_adapted_seed168 outputs/runs/adni_adapted_seed169 outputs/runs/adni_adapted_seed170
pytest tests
```

## Summary of results (3 seeds, mean ± SD)
| | ADNI test | NACC |
|---|---|---|
| Macro AUC | 0.750 ± 0.012 | 0.729 ± 0.009 |
| Balanced accuracy | 0.562 ± 0.025 | 0.480 ± 0.038 |
| ECE (temperature-scaled) | 0.060 ± 0.015 | 0.139 ± 0.103 |
| AURC (entropy) | 0.374 ± 0.032 | 0.469 ± 0.151 |

Per-model values and NACC − ADNI bootstrap intervals: `results/`.

## License and acknowledgements
AGPL-3.0, following the license of the original Liu et al. code this model is ported from. Data used in this work were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu) and from the National Alzheimer's Coordinating Center (NACC; NIA/NIH Grant U24 AG072122).
