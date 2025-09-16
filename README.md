# RNS Interictal Biomarkers Analysis Scripts

This repository contains two analysis scripts used in the manuscript:

- `weighted_median.py`: computes weighted median distances between iEEG and RNS contacts using biomarker percentages (HFOs/MI).
- `thresholding_loocv.py`: performs leave-one-out cross-validation with linear discriminant analysis (LDA) on patient-level features and produces ROC/AUC.

## Requirements
See `requirements.txt`.

## How to run

1) Weighted median analysis
```bash
python weighted_median.py

2) Thresholding with LOOCV/LDA
python thresholding_loocv.py

Note: These scripts expect de-identified, pre-aggregated input files. Patient-level protected health information (PHI) is not included.

License
MIT License