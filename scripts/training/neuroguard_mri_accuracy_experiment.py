"""NeuroGuard AI: safe MRI-only feature-expansion experiment.

This file never reads or evaluates the TEST partition during development and
never overwrites a deployed MRI model.

Usage (from project root):
  python scripts\training\neuroguard_mri_accuracy_experiment.py --audit
  python scripts\training\neuroguard_mri_accuracy_experiment.py --train

Dependencies: numpy, pandas, scipy, scikit-learn, nibabel, matplotlib, joblib.
Output: data/processed/mri_classifier/radiomics_v2_experiment/
"""

from __future__ import annotations

import argparse
import json
import math
import time
import traceback
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import ndimage, stats
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RNG = 42
CLASS_NAMES = ("CN", "MCI", "AD")
LABEL_TO_INT = {x: i for i, x in enumerate(CLASS_NAMES)}


def norm_diag(x):
    x = str(x).strip().upper().replace("-", "_").replace(" ", "_")
    return {"NORMAL": "CN", "CONTROL": "CN", "HEALTHY_CONTROL": "CN",
            "ALZHEIMER": "AD", "ALZHEIMERS": "AD", "ALZHEIMER_DISEASE": "AD",
            "DEMENTIA": "AD", "EMCI": "MCI", "LMCI": "MCI"}.get(x, x)


def norm_split(x):
    x = str(x).strip().upper()
    return {"TR": "TRAIN", "TRAINING": "TRAIN", "VAL": "VALIDATION",
            "VALID": "VALIDATION", "DEV": "VALIDATION", "EVAL": "VALIDATION",
            "HOLDOUT": "TEST", "TESTING": "TEST"}.get(x, x)


def column(df, options, kind, required=True):
    by_name = {str(c).strip().lower(): c for c in df.columns}
    for name in options:
        if name.lower() in by_name:
            return by_name[name.lower()]
    if required:
        raise ValueError(f"Cannot locate {kind} column; available columns: {list(df.columns)}")
    return None


def locate_one(root, candidate_paths, description, required=True):
    for rel in candidate_paths:
        p = (root / rel).resolve()
        if p.is_file():
            return p
    if required:
        lines = "\n".join("   " + str(root / p) for p in candidate_paths)
        raise FileNotFoundError(f"{description} not found. Checked:\n{lines}\nUse --help to supply an explicit path.")
    return None


def infer_root(script):
    p = Path(script).resolve()
    for base in (p.parent, *p.parents):
        if (base / "data" / "processed").is_dir():
            return base
    return p.parent.parent.parent if len(p.parents) > 2 else Path.cwd()


def load_split(path):
    df = pd.read_csv(path, dtype=str)
    idc = column(df, ("PTID", "patient_id", "subject_id", "subject", "participant_id", "RID"), "patient ID")
    sc = column(df, ("SPLIT", "partition", "subset", "set"), "split")
    dc = column(df, ("DIAGNOSIS", "diagnosis", "label", "class", "group", "DX"), "diagnosis")
    data = pd.DataFrame({"PTID": df[idc].astype(str).str.strip(),
                         "SPLIT": df[sc].map(norm_split),
                         "DIAGNOSIS": df[dc].map(norm_diag)})
    unknown_splits = sorted(set(data.SPLIT) - {"TRAIN", "VALIDATION", "TEST"})
    unknown_diagnoses = sorted(set(data.DIAGNOSIS) - set(CLASS_NAMES))
    if unknown_splits or unknown_diagnoses:
        raise ValueError(f"Unknown splits={unknown_splits}, labels={unknown_diagnoses}. Do not silently recode labels.")
    if data.PTID.isna().any() or (data.PTID == "").any():
        raise ValueError("Missing patient IDs.")
    # No participant may be shared between data partitions.
    overlap = data.groupby("PTID")["SPLIT"].nunique()
    if overlap.max() > 1:
        raise ValueError(f"PATIENT DATA LEAKAGE: {sum(overlap > 1)} patient IDs appear in multiple splits!")
    inconsistent_labels = data.groupby("PTID")["DIAGNOSIS"].nunique()
    if inconsistent_labels.max() > 1:
        raise ValueError("Some patients have different CN/MCI/AD labels across records. Resolve visit-level labels first.")
    if data.PTID.duplicated().any():
        n = int(data.PTID.duplicated().sum())
        print(f"INFO: {n} identical duplicate patient rows removed (no cross-split duplication).")
        data = data.drop_duplicates(subset=["PTID"], keep="first")
    for partition in ("TRAIN", "VALIDATION", "TEST"):
        if partition not in set(data.SPLIT):
            raise ValueError(f"Expected partition {partition!r} is missing.")
    return data


def roi_paths(roi_root, ptid):
    """Find an ROI pair in common NeuroGuard layouts without scanning unrelated data."""
    p = str(ptid)
    candidates = []
    for folder in (roi_root / p, roi_root, roi_root / p / "rois"):
        for extension in (".nii.gz", ".nii"):
            candidates.append((folder / f"{p}_left_roi{extension}",
                               folder / f"{p}_right_roi{extension}"))
    for left, right in candidates:
        if left.is_file() and right.is_file():
            return left, right
    return candidates[0]
