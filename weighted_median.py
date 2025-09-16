#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
weighted_median.py
Utilities to compute patient-level weighted median distances and compare groups.

Input format (CSV example):
    patient_id,outcome,distance_mm,MNI_HFO_pct,STE_HFO_pct,MI_pct
    P001,Good,12.3,0.8,0.3,1.1
    ...

- outcome: "Good" or "Poor"
- distance_mm: float (distance from iEEG bipolar midpoint to nearest RNS contact)
- *_pct: float (percentage within patient; can sum to <=100 across channels)

This script exposes:
  - weighted_median(values, weights)
  - compute_patient_weighted_medians(df, biomarker_col)
  - compare_groups_mwu(patient_medians_df)

Author: <Sotaro Kanai / Nariai Lab>
License: MIT
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from typing import Tuple

# -------------------------------
# Core utilities
# -------------------------------

def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """
    Compute the weighted median: the point where cumulative weight reaches >= 50%.
    Parameters
    ----------
    values : np.ndarray
        1-D array of distances (float).
    weights : np.ndarray
        1-D array of non-negative weights (float). Not required to sum to 1 or 100.

    Returns
    -------
    float
        Weighted median of `values` with weights `weights`.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.ndim != 1 or weights.ndim != 1 or values.size != weights.size:
        raise ValueError("`values` and `weights` must be 1-D arrays of equal length.")
    if np.any(weights < 0):
        raise ValueError("Weights must be non-negative.")
    if weights.sum() == 0:
        # If all weights are zero, fallback to unweighted median
        return float(np.median(values))
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cumsum = np.cumsum(w_sorted)
    cutoff = 0.5 * w_sorted.sum()
    idx = int(np.searchsorted(cumsum, cutoff, side="left"))
    idx = min(idx, v_sorted.size - 1)
    return float(v_sorted[idx])

@dataclass
class PatientMedian:
    patient_id: str
    outcome: str
    weighted_median_mm: float

def compute_patient_weighted_medians(
    df: pd.DataFrame,
    biomarker_col: str,
    distance_col: str = "distance_mm",
    patient_col: str = "patient_id",
    outcome_col: str = "outcome",
    min_positive_weight: float = 0.0,
) -> pd.DataFrame:
    """
    Compute per-patient weighted median distances for a given biomarker column.

    Parameters
    ----------
    df : pd.DataFrame
        Long-form table with columns:
        [patient_id, outcome, distance_mm, <biomarker_col>].
    biomarker_col : str
        Column name of the biomarker percentage used as weights.
    distance_col : str
        Column with distances in mm.
    patient_col : str
        Column with patient identifiers.
    outcome_col : str
        Column with 'Good' / 'Poor' labels (or similar).
    min_positive_weight : float
        Exclude rows where biomarker weight <= this value.

    Returns
    -------
    pd.DataFrame
        Columns: [patient_id, outcome, weighted_median_mm]
    """
    required = {patient_col, outcome_col, distance_col, biomarker_col}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    rows = []
    for pid, sub in df.groupby(patient_col):
        sub = sub[sub[biomarker_col] > min_positive_weight]
        if sub.empty:
            continue
        wm = weighted_median(sub[distance_col].values, sub[biomarker_col].values)
        outcome = str(sub[outcome_col].iloc[0])
        rows.append(PatientMedian(pid, outcome, wm).__dict__)
    return pd.DataFrame(rows)

def compare_groups_mwu(patient_medians_df: pd.DataFrame) -> Tuple[float, float]:
    """
    Mann–Whitney U test and RBC effect size on patient-level weighted medians.

    Parameters
    ----------
    patient_medians_df : pd.DataFrame
        Columns: [patient_id, outcome, weighted_median_mm]

    Returns
    -------
    (p_value, rbc)
        Two-sided p-value and rank-biserial correlation.
    """
    if patient_medians_df.empty:
        return (np.nan, np.nan)
    g = patient_medians_df[patient_medians_df["outcome"] == "Good"]["weighted_median_mm"].values
    p = patient_medians_df[patient_medians_df["outcome"] == "Poor"]["weighted_median_mm"].values
    if g.size == 0 or p.size == 0:
        return (np.nan, np.nan)
    u, pval = mannwhitneyu(g, p, alternative="two-sided")
    n1, n2 = g.size, p.size
    rbc = 1.0 - (2.0 * u) / (n1 * n2)
    return float(pval), float(rbc)

# -------------------------------
# Example usage (synthetic demo)
# -------------------------------
if __name__ == "__main__":
    # Synthetic demo to illustrate usage; replace with real CSV load in practice.
    rng = np.random.default_rng(42)
    n_pat = 18
    rows = []
    for i in range(n_pat):
        pid = f"P{i+1:03d}"
        outcome = "Good" if i < 10 else "Poor"
        # 120 bipolar channels per patient (synthetic)
        distances = rng.uniform(0, 60, size=120)
        # Make Good group slightly enriched with small distances
        base = 2.0 if outcome == "Good" else 1.0
        mni_pct = base * np.exp(-distances/25.0)  # synthetic distribution
        for d, w in zip(distances, mni_pct):
            rows.append({"patient_id": pid, "outcome": outcome,
                         "distance_mm": d, "MNI_HFO_pct": w})

    demo = pd.DataFrame(rows)
    pm = compute_patient_weighted_medians(demo, biomarker_col="MNI_HFO_pct")
    pval, rbc = compare_groups_mwu(pm)
    print("Demo patient-level weighted medians (head):")
    print(pm.head())
    print(f"Mann–Whitney p={pval:.4f}, RBC={rbc:.2f}")
