#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
thresholding_loocv.py
Distance-thresholding with LOOCV + LDA to compute ROC/AUC.

For each distance threshold T and biomarker column, we compute PER PATIENT:
    ratio = (sum of biomarker % within T) / (sum of biomarker % outside T + eps)

We then train an LDA classifier under LOOCV using these ratios as the single feature,
accumulate decision scores for all held-out patients, and derive ROC/AUC per T.

Input format (CSV example; long form):
    patient_id,outcome,distance_mm,MNI_HFO_pct,STE_HFO_pct,MI_pct
    P001,Good,12.3,0.8,0.3,1.1
    ...

Author: <Sotaro Kanai / Nariai Lab>
License: MIT
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import roc_curve, auc

def compute_patient_ratio(
    df: pd.DataFrame,
    biomarker_col: str,
    threshold_mm: float,
    distance_col: str = "distance_mm",
    patient_col: str = "patient_id",
    eps: float = 1e-8
) -> pd.DataFrame:
    """
    Compute per-patient ratio = sum(biomarker within T) / sum(biomarker outside T).

    Returns a DataFrame with columns: [patient_id, outcome, ratio]
    """
    required = {patient_col, "outcome", distance_col, biomarker_col}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    rows = []
    for pid, sub in df.groupby(patient_col):
        outcome = str(sub["outcome"].iloc[0])
        within = float(sub.loc[sub[distance_col] <= threshold_mm, biomarker_col].sum())
        outside = float(sub.loc[sub[distance_col] > threshold_mm, biomarker_col].sum())
        ratio = within / (outside + eps)
        rows.append({"patient_id": pid, "outcome": outcome, "ratio": ratio})
    return pd.DataFrame(rows)

def lda_loocv_scores(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit LDA in LOOCV and return (y_true, decision_scores).
    y: binary array where 0=Good, 1=Poor (or similar mapping).
    """
    loo = LeaveOneOut()
    y_true, y_scores = [], []
    for train_idx, test_idx in loo.split(X):
        model = LinearDiscriminantAnalysis()
        model.fit(X[train_idx], y[train_idx])
        # decision_function is available for binary LDA in scikit-learn
        s = model.decision_function(X[test_idx])[0]
        y_scores.append(float(s))
        y_true.append(int(y[test_idx][0]))
    return np.asarray(y_true), np.asarray(y_scores)

def auc_per_threshold(
    df: pd.DataFrame,
    biomarker_col: str,
    thresholds_mm: List[float]
) -> Dict[float, float]:
    """
    Compute AUC for each threshold for a given biomarker column.

    Returns
    -------
    dict: {threshold_mm: AUC}
    """
    auc_map: Dict[float, float] = {}
    for T in thresholds_mm:
        ratios = compute_patient_ratio(df, biomarker_col, threshold_mm=T)
        # map outcome to y (0=Good, 1=Poor)
        y = ratios["outcome"].map({"Good": 0, "Poor": 1}).to_numpy()
        X = ratios[["ratio"]].to_numpy(dtype=float)
        # LOOCV LDA
        y_true, y_scores = lda_loocv_scores(X, y)
        fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
        auc_map[T] = float(auc(fpr, tpr))
    return auc_map

# -------------------------------
# Example usage (synthetic demo)
# -------------------------------
if __name__ == "__main__":
    # Build synthetic long-form data; replace with real CSV load in practice.
    rng = np.random.default_rng(0)
    n_pat = 18
    rows = []
    for i in range(n_pat):
        pid = f"P{i+1:03d}"
        outcome = "Good" if i < 10 else "Poor"
        # 200 rows per patient (distance 0–60mm)
        dists = rng.uniform(0, 60, size=200)
        # Biomarker percentages (synthetic): Good has higher concentration at small distances
        bm = (2.0 if outcome == "Good" else 1.0) * np.exp(-dists / 20.0)
        for d, w in zip(dists, bm):
            rows.append({"patient_id": pid, "outcome": outcome,
                         "distance_mm": d, "MNI_HFO_pct": w,
                         "STE_HFO_pct": w * 0.6 + 0.01, "MI_pct": w * 0.8})
    demo = pd.DataFrame(rows)

    thresholds = list(range(10, 55, 5))  # 10–50 mm
    for biomarker in ["MNI_HFO_pct", "STE_HFO_pct", "MI_pct"]:
        auc_map = auc_per_threshold(demo, biomarker, thresholds)
        print(f"{biomarker} AUC by threshold:")
        for T in thresholds:
            print(f"  T={T:2d} mm -> AUC={auc_map[T]:.3f}")
