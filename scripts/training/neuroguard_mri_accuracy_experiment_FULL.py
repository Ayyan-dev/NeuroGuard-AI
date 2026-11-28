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


def feature_tables(root, split, features_override=None, baseline_override=None):
    bp = Path(baseline_override).resolve() if baseline_override else locate_one(root, [
        "data/processed/mri_classifier/best_mri_classifier.joblib",
    ], "Original MRI baseline model", required=False)
    fp = Path(features_override).resolve() if features_override else locate_one(root, [
        "data/processed/full_adni_hippocampus_pipeline/hippocampus_features.csv",
        "data/processed/mri_classifier/hippocampus_features.csv",
    ], "Original hippocampus features", required=False)
    if not fp or not fp.exists():
        print("WARNING: Original 8-feature CSV not found. Experiment will use MRI radiomic-style features alone.")
        return None, [], fp, bp
    frame = pd.read_csv(fp)
    idc = column(frame, ("PTID", "patient_id", "subject_id", "subject", "participant_id"), "feature patient ID")
    frame = frame.rename(columns={idc: "PTID"})
    frame.PTID = frame.PTID.astype(str).str.strip()
    if frame.PTID.duplicated().any():
        raise ValueError("Original hippocampus feature CSV has duplicate PTIDs. Do not merge without resolving them.")
    features = []
    if bp and bp.is_file():
        try:
            package = joblib.load(bp)
            if isinstance(package, dict):
                features = list(package.get("features", package.get("feature_names", [])))
        except Exception as exc:
            print(f"WARNING: Cannot read baseline joblib feature names: {exc}")
    if not features:
        features = [str(c) for c in frame.columns if c != "PTID" and
                    any(s in str(c).lower() for s in ("hippocamp", "volume", "asymmetry"))]
        # Prevent unintentional non-MRI clinical information entering an MRI-only model.
        features = [c for c in features if not any(s in c.lower() for s in ("mmse", "cdr", "faq", "adas", "age", "gender", "sex", "diagnos"))]
        print(f"WARNING: Using {len(features)} inferred volume-feature columns; check list printed below.")
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise ValueError(f"Original model expects features absent from CSV: {missing}")
    features = [str(c) for c in features]
    print(f"Original feature CSV: {fp}\nVolume feature columns ({len(features)}): {features}")
    if not features:
        return None, [], fp, bp
    frame = frame[["PTID", *features]].copy()
    for c in features:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return frame, features, fp, bp


def safe_summary(values, prefix):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) < 24:
        raise ValueError(f"{prefix}: too few valid voxels ({len(a)})")
    lo, hi = np.percentile(a, [1, 99])
    a = np.clip(a, lo, hi)
    center = float(np.median(a))
    scale = float(np.percentile(a, 75) - np.percentile(a, 25))
    if scale < 1e-8:
        scale = float(np.std(a))
    if scale < 1e-8:
        scale = 1.0
    z = (a - center) / scale
    q = np.percentile(z, [2, 5, 10, 20, 25, 50, 75, 80, 90, 95, 98])
    hist, _ = np.histogram(z, bins=24, range=(-4, 4))
    p = hist.astype(float)
    p /= max(1, p.sum())
    d = {f"{prefix}_norm_mean": float(z.mean()),
         f"{prefix}_norm_std": float(z.std()),
         f"{prefix}_norm_skew": float(stats.skew(z, bias=False)),
         f"{prefix}_norm_kurtosis": float(stats.kurtosis(z, bias=False)),
         f"{prefix}_norm_mad": float(np.median(np.abs(z - np.median(z)))),
         f"{prefix}_norm_entropy": float(-np.sum(p * np.log2(p + 1e-12))),
         f"{prefix}_norm_energy": float(np.mean(z ** 2)),
         f"{prefix}_norm_range": float(np.max(z) - np.min(z)),
         f"{prefix}_orig_median": center,
         f"{prefix}_orig_iqr": scale}
    for qq, v in zip((2, 5, 10, 20, 25, 50, 75, 80, 90, 95, 98), q):
        d[f"{prefix}_q{qq}"] = float(v)
    for th in (-2., -1., -.5, 0., .5, 1., 2.):
        d[f"{prefix}_fraction_gt_{str(th).replace('-', 'm').replace('.', 'p')}"] = float((z > th).mean())
    return d


def glcm_stats(image, mask, offsets):
    """Masked 3-D co-occurrence measurements, quantized per ROI (not IBSI/PyRadiomics)."""
    good_voxels = image[mask]
    if len(good_voxels) < 24:
        raise ValueError("Image mask has too few voxels")
    a, b = np.percentile(good_voxels, [2, 98])
    scaled = np.clip((image.astype(np.float32) - a) / (max(b - a, 1e-8)), 0, 0.999999)
    q = (scaled * 16).astype(np.int32)
    all_metrics = []
    n_levels = 16
    i, j = np.meshgrid(np.arange(n_levels), np.arange(n_levels), indexing="ij")
    for delta in offsets:
        sa = tuple(slice(None, -d) if d else slice(None) for d in delta)
        sb = tuple(slice(d, None) if d else slice(None) for d in delta)
        valid = mask[sa] & mask[sb]
        if int(valid.sum()) < 16:
            continue
        aa = q[sa][valid]
        bb = q[sb][valid]
        c = np.bincount(16 * aa + bb, minlength=256).reshape(16, 16).astype(np.float64)
        c += c.T
        p = c / c.sum()
        pi, pj = p.sum(axis=1), p.sum(axis=0)
        mi, mj = (i * p).sum(), (j * p).sum()
        std_i = math.sqrt(max(1e-12, ((i - mi) ** 2 * p).sum()))
        std_j = math.sqrt(max(1e-12, ((j - mj) ** 2 * p).sum()))
        all_metrics.append({
            "contrast": float((((i - j) ** 2) * p).sum()),
            "dissimilarity": float((np.abs(i - j) * p).sum()),
            "homogeneity": float((p / (1.0 + (i-j)**2)).sum()),
            "asm": float((p*p).sum()),
            "entropy": float(-(p * np.log2(p + 1e-12)).sum()),
            "correlation": float((((i-mi) * (j-mj) * p).sum()) / (std_i * std_j)),
            "maxprob": float(p.max()),
            "grey_mean": float((i * p).sum()),
            "grey_variance": float((pi * (np.arange(16) - mi)**2).sum()),
        })
    if not all_metrics:
        return {}
    return {f"glcm_{k}_mean": float(np.mean([r[k] for r in all_metrics])) for k in all_metrics[0]} | \
           {f"glcm_{k}_std": float(np.std([r[k] for r in all_metrics])) for k in all_metrics[0]}


def extract_roi(path):
    import nibabel as nib
    nii = nib.load(str(path))
    a = np.asarray(nii.get_fdata(dtype=np.float32), dtype=np.float32)
    if a.ndim != 3:
        raise ValueError(f"Expected 3-D ROI, got shape {a.shape} at {path}")
    finite = np.isfinite(a)
    mask = finite & (np.abs(a) > 1e-8)
    if mask.sum() < 32:
        raise ValueError(f"Empty or near-empty ROI {path}; mask contains {mask.sum()} voxels")
    # The ROI files must have zero-valued background. A true tissue mask is better.
    if mask.mean() > 0.92:
        raise ValueError(f"ROI {path} has {mask.mean():.0%} nonzero voxels. No reliable ROI/background mask; provide segmented ROI data.")
    spacing = np.asarray(nii.header.get_zooms()[:3], dtype=np.float64)
    coords = np.nonzero(mask)
    lo = np.array([v.min() for v in coords])
    hi = np.array([v.max()+1 for v in coords])
    ext = (hi - lo).astype(float)
    box_mm = ext * spacing
    voxel_count = int(mask.sum())
    features = {
        "voxel_count": float(voxel_count),
        "volume_mm3": float(voxel_count * np.prod(spacing)),
        "occupancy": float(voxel_count / np.prod(ext)),
        "bbox_mm_x": float(box_mm[0]),
        "bbox_mm_y": float(box_mm[1]),
        "bbox_mm_z": float(box_mm[2]),
        "bbox_elongation": float(np.max(box_mm) / max(np.min(box_mm), 1e-6)),
    }
    # Analyze the tightly cropped ROI for less memory use and to avoid edge artifacts.
    sl = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    crop = a[sl].copy()
    m = mask[sl]
    values = crop[m]
    features.update(safe_summary(values, "intensity"))
    # Shape approximate surface area, tissue spatial covariance; not standard PyRadiomics shape features.
    per_axis_faces = []
    for axis in range(3):
        eroded = ndimage.binary_erosion(m, structure=ndimage.generate_binary_structure(3, 1), border_value=0)
        per_axis_faces.append(float((m & ~eroded).sum()))
    features["boundary_fraction"] = float(per_axis_faces[0] / voxel_count)
    coord = np.asarray(np.nonzero(m), dtype=float).T
    if len(coord) >= 4:
        cov = np.cov(coord * spacing, rowvar=False)
        eig = np.maximum(np.linalg.eigvalsh(cov), 1e-12)
        features["axis_var_min"] = float(eig[0])
        features["axis_var_mid"] = float(eig[1])
        features["axis_var_max"] = float(eig[2])
        features["axis_flatness"] = float(eig[0] / eig[-1])
        features["axis_linearity"] = float(eig[1] / eig[-1])
    # Normalize intensities within each patient/ROI so intensity scale is comparable.
    median = float(np.median(values))
    iqr = float(np.subtract(*np.percentile(values, [75, 25])))
    scale = iqr if iqr > 1e-8 else max(float(values.std()), 1.0)
    z = np.clip((crop - median) / scale, -6, 6)
    # Textures inside ROI, excluding original-background border from a core subset.
    core = ndimage.binary_erosion(m, iterations=1, border_value=0)
    if core.sum() < 64:
        core = m
    for sigma in (0.8, 1.5, 2.5):
        smooth = ndimage.gaussian_filter(z * m, sigma=sigma, mode="reflect")
        laplace = ndimage.gaussian_laplace(z * m, sigma=sigma, mode="reflect")
        grad = np.sqrt(sum(g**2 for g in np.gradient(smooth)))
        for field, image in (("smooth", smooth), ("laplacian", laplace), ("gradient", grad)):
            v = np.asarray(image[core], dtype=float)
            prefix = f"{field}_sigma{str(sigma).replace('.', 'p')}"
            features[f"{prefix}_mean"] = float(np.mean(v))
            features[f"{prefix}_std"] = float(np.std(v))
            features[f"{prefix}_p10"] = float(np.percentile(v, 10))
            features[f"{prefix}_p90"] = float(np.percentile(v, 90))
    offsets = ((1,0,0), (0,1,0), (0,0,1), (1,1,0), (0,1,1), (1,0,1))
    features.update(glcm_stats(z, core, offsets))
    # No inf/nan features allowed to poison a model.
    return {k: float(v) if np.isfinite(v) else np.nan for k, v in features.items()}


def extract_subject(ptid, roi_root):
    left, right = roi_paths(roi_root, ptid)
    if not left.is_file() or not right.is_file():
        raise FileNotFoundError(f"Missing ROI(s): {left} / {right}")
    l = extract_roi(left)
    r = extract_roi(right)
    row = {"PTID": str(ptid)}
    row.update({f"rad_left_{k}": v for k, v in l.items()})
    row.update({f"rad_right_{k}": v for k, v in r.items()})
    for k in l:
        if k in r:
            a, b = l[k], r[k]
            row[f"rad_lr_average_{k}"] = float((a+b) / 2.0)
            row[f"rad_lr_diff_{k}"] = float(a-b)
            # Relative asymmetry for stable positive shape and texture quantities only.
            if any(s in k for s in ("volume", "voxel_count", "bbox_mm", "axis_var", "occupancy", "boundary_fraction")):
                row[f"rad_lr_asymmetry_{k}"] = float((a-b) / (abs(a)+abs(b)+1e-6))
    return row


def get_cache(pts, roi_root, out, rebuild=False):
    path = out / "train_validation_mri_radiomics_cache.csv"
    failures_path = out / "missing_or_failed_rois.json"
    requested = set(str(x) for x in pts)
    if path.exists() and not rebuild:
        cache = pd.read_csv(path, dtype={"PTID": str})
        if requested <= set(cache.PTID):
            print(f"Using cached MRI features: {path}")
            return cache[cache.PTID.isin(requested)].copy()
        print("Cache does not cover all requested patients; rebuilding.")
    rows, failures = [], []
    ts = time.time()
    pts = list(pts)
    print(f"Extracting MRI features from {len(pts)} TRAIN+VALIDATION patients. TEST is not read.", flush=True)
    for idx, pid in enumerate(pts, 1):
        try:
            rows.append(extract_subject(pid, roi_root))
        except Exception as exc:
            failures.append({"PTID": pid, "error": f"{type(exc).__name__}: {exc}"})
        if idx == 1 or idx % 10 == 0 or idx == len(pts):
            print(f"  {idx}/{len(pts)} patients | completed={len(rows)}, failed={len(failures)} | {int(time.time()-ts)}s", flush=True)
    failures_path.write_text(json.dumps(failures, indent=2), encoding="utf-8")
    if failures:
        print(f"Missing/bad ROI log: {failures_path}\nFirst two errors: {failures[:2]}")
    if len(rows) < len(pts) * .90:
        raise RuntimeError(f"Only {len(rows)}/{len(pts)} patients processed (<90%). Check ROI paths and segmentation before training.")
    cache = pd.DataFrame(rows)
    cache.to_csv(path, index=False)
    print(f"Radiomic-style MRI features saved to: {path} ({len(cache.columns)-1} columns)")
    return cache


def safe_models(ncols, cv, jobs):
    k_values = sorted(set(k for k in (12, 24, 48, 80) if k <= ncols))
    if not k_values:
        k_values = [min(ncols, 12)]
    models = {}
    models["Radiomics + RBF SVM"] = (
        Pipeline([("impute", SimpleImputer(strategy="median")),
                  ("scale", StandardScaler()), ("select", SelectKBest(f_classif)),
                  ("model", __import__('sklearn.svm', fromlist=['SVC']).SVC(kernel="rbf", class_weight="balanced"))]),
        {"select__k": k_values, "model__C": [0.1, 1.0, 10.0], "model__gamma": ["scale"]})
    models["Radiomics + ExtraTrees"] = (
        Pipeline([("impute", SimpleImputer(strategy="median")), ("select", SelectKBest(f_classif)),
                  ("model", ExtraTreesClassifier(n_estimators=220, class_weight="balanced", random_state=RNG, n_jobs=1))]),
        {"select__k": k_values, "model__min_samples_leaf": [2, 5], "model__max_depth": [6, None]})
    models["Radiomics + Logistic Regression"] = (
        Pipeline([("impute", SimpleImputer(strategy="median")),
                  ("scale", StandardScaler()), ("select", SelectKBest(f_classif)),
                  ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RNG))]),
        {"select__k": k_values, "model__C": [0.03, 0.3, 3.0]})
    return models


def prepare_xy(data, feature_cols):
    for c in feature_cols:
        data[c] = pd.to_numeric(data[c], errors="coerce")
        data[c] = data[c].replace([np.inf, -np.inf], np.nan)
    return data


def compute_scores(ytrue, yhat):
    return {"accuracy": float(accuracy_score(ytrue, yhat)),
            "balanced_accuracy": float(balanced_accuracy_score(ytrue, yhat)),
            "macro_f1": float(f1_score(ytrue, yhat, average="macro", zero_division=0)),
            "confusion_matrix_cn_mci_ad": confusion_matrix(ytrue, yhat, labels=[0,1,2]).tolist()}


def train(args, root, split, roi_root, out):
    out.mkdir(parents=True, exist_ok=True)
    dev = split[split.SPLIT.isin(("TRAIN", "VALIDATION"))].copy()
    train_rows = dev[dev.SPLIT == "TRAIN"]
    val_rows = dev[dev.SPLIT == "VALIDATION"]
    if train_rows.DIAGNOSIS.nunique() < 3 or val_rows.DIAGNOSIS.nunique() < 3:
        raise ValueError("TRAIN and VALIDATION must each contain all 3 diagnoses (CN, MCI, AD).")
    print("\n== SAFE DEVELOPMENT PROTOCOL ==\nTraining only on TRAIN; model selection on VALIDATION. TEST images/labels are not read.\n")
    cache = get_cache(dev.PTID.astype(str).tolist(), roi_root, out, rebuild=args.rebuild)
    vols, volume_cols, _, _ = feature_tables(root, split, args.features, args.baseline)
    data = dev.merge(cache, on="PTID", how="inner", validate="one_to_one")
    if vols is not None:
        data = data.merge(vols, on="PTID", how="left", validate="one_to_one")
    if len(data) < .95 * len(dev):
        print(f"WARNING: Dropped {len(dev)-len(data)} patients because of missing/bad MRI ROI. Compare same patients across models.")
    train_set = data[data.SPLIT == "TRAIN"].copy()
    validation = data[data.SPLIT == "VALIDATION"].copy()
    rad_cols = [c for c in data.columns if c.startswith("rad_")]
    if len(rad_cols) < 30:
        raise ValueError(f"Only {len(rad_cols)} radiomic-style features; expected many more.")
    all_cols = list(dict.fromkeys(volume_cols + rad_cols))
    prepare_xy(train_set, all_cols)
    prepare_xy(validation, all_cols)
    # Drop all-missing and constant training columns; never use validation labels for feature cleanup.
    all_cols = [c for c in all_cols if train_set[c].notna().sum() >= max(8, int(.80 * len(train_set)))
                and train_set[c].nunique(dropna=True) > 1]
    volume_cols = [c for c in volume_cols if c in all_cols]
    train_y = train_set.DIAGNOSIS.map(LABEL_TO_INT).to_numpy(dtype=int)
    val_y = validation.DIAGNOSIS.map(LABEL_TO_INT).to_numpy(dtype=int)
    count_min = min(np.bincount(train_y))
    if count_min < 2:
        raise ValueError("Too few patients for stratified CV in at least one class.")
    folds = min(4, int(count_min))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RNG)
    print(f"Training patients={len(train_set)}; validation patients={len(validation)}")
    print(f"Train distribution: {train_set.DIAGNOSIS.value_counts().to_dict()}")
    print(f"Validation distribution: {validation.DIAGNOSIS.value_counts().to_dict()}")
    print(f"MRI features: volume={len(volume_cols)}; radiomics={len(rad_cols)}; usable={len(all_cols)}")
    results, candidates = [], {}
    if volume_cols:
        from sklearn.svm import SVC
        baseline = Pipeline([("impute", SimpleImputer(strategy="median")),
                             ("scale", StandardScaler()),
                             ("model", SVC(class_weight="balanced", kernel="rbf"))])
        specifications = {"8-volume RBF SVM baseline": (baseline, {"model__C": [0.1, 1, 10]})}
    else:
        specifications = {}
    specifications.update(safe_models(len(all_cols), cv, args.jobs))
    for name, (estimator, params) in specifications.items():
        is_volume = name.startswith("8-volume")
        cols = volume_cols if is_volume else all_cols
        xtr = train_set[cols]
        xval = validation[cols]
        print(f"\nTraining {name} using {len(cols)} MRI feature columns...", flush=True)
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            search = GridSearchCV(estimator, params, scoring="f1_macro", cv=cv,
                                  n_jobs=args.jobs, refit=True, error_score="raise")
            search.fit(xtr, train_y)
        pred = search.predict(xval)
        scores = compute_scores(val_y, pred)
        record = {"model": name, "train_cv_macro_f1": float(search.best_score_),
                  "validation_accuracy": scores["accuracy"],
                  "validation_balanced_accuracy": scores["balanced_accuracy"],
                  "validation_macro_f1": scores["macro_f1"],
                  "validation_confusion_matrix_cn_mci_ad": scores["confusion_matrix_cn_mci_ad"],
                  "best_params": search.best_params_, "seconds": round(time.time()-t0, 2)}
        print(f"  CV macro F1={100*search.best_score_:.2f}% | VALIDATION accuracy={100*scores['accuracy']:.2f}% "+
              f"balanced accuracy={100*scores['balanced_accuracy']:.2f}% macro F1={100*scores['macro_f1']:.2f}%")
        results.append(record)
        candidates[name] = (search.best_estimator_, cols)
    results.sort(key=lambda r: (r["validation_macro_f1"], r["validation_balanced_accuracy"],
                                r["validation_accuracy"]), reverse=True)
    winner = results[0]
    winning_model, winning_cols = candidates[winner["model"]]
    bundle = {"model": winning_model, "name": winner["model"], "feature_columns": winning_cols,
              "classes": list(CLASS_NAMES), "development_results": winner,
              "status": "EXPERIMENTAL_NOT_DEPLOYED", "test_evaluated": False,
              "feature_extractor": "neuroguard_mri_accuracy_experiment.py"}
    joblib.dump(bundle, out / "development_best_model_DO_NOT_DEPLOY.joblib")
    (out / "validation_leaderboard.json").write_text(json.dumps({
        "test_evaluated": False, "train_patients": len(train_set), "validation_patients": len(validation),
        "feature_count": len(all_cols), "ranking": results}, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(results).drop(columns=["best_params", "validation_confusion_matrix_cn_mci_ad"]).to_csv(
        out / "validation_leaderboard.csv", index=False)
    make_plot(results, out)
    print("\n" + "="*78 + "\nNEUROGUARD MRI DEVELOPMENT RESULT — VALIDATION ONLY\n" + "="*78)
    print(pd.DataFrame(results)[["model", "train_cv_macro_f1", "validation_accuracy",
                                 "validation_balanced_accuracy", "validation_macro_f1"]].to_string(index=False, float_format=lambda x: f"{x*100:.2f}%"))
    print(f"\nBEST VALIDATION MODEL: {winner['model']}")
    print(f"VALIDATION accuracy={winner['validation_accuracy']*100:.2f}% | "+
          f"balanced accuracy={winner['validation_balanced_accuracy']*100:.2f}% | "+
          f"macro F1={winner['validation_macro_f1']*100:.2f}%")
    print("WARNING: These are VALIDATION metrics, not test metrics. The existing 56.90% "+
          "ensemble number came from exploratory TEST evaluation: do not compare the values as if measured on the same patients.")
    print(f"\nGraph: {out / 'validation_model_comparison.png'}")
    print(f"Report: {out / 'validation_leaderboard.json'}")
    print("Existing deployed model was not modified.")


def make_plot(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["model"] for r in results]
    metrics = [("validation_accuracy", "Accuracy"), ("validation_balanced_accuracy", "Balanced accuracy"),
               ("validation_macro_f1", "Macro F1")]
    xx = np.arange(len(names), dtype=float)
    fig, ax = plt.subplots(figsize=(12, max(4.7, len(names)*.85 + 1.5)))
    for j, (key, label) in enumerate(metrics):
        ys = np.array([r[key] * 100 for r in results])
        offset = (j-1) * .25
        bars = ax.barh(xx + offset, ys, height=.22, label=label)
        for bar, v in zip(bars, ys):
            ax.text(v + .8, bar.get_y() + bar.get_height()/2, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_yticks(xx, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xlabel("Percent (%)")
    ax.set_title("NeuroGuard MRI — VALIDATION results (not independent TEST)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "validation_model_comparison.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


def audit(split, roi_root, root, features_override, baseline_override, split_path):
    print("NEUROGUARD MRI DATA AUDIT")
    print(f"Project root: {root}\nSplit CSV: {split_path}\nROI root: {roi_root}")
    print("\nPatient counts by fixed split / diagnosis:")
    print(pd.crosstab(split.SPLIT, split.DIAGNOSIS).reindex(index=["TRAIN", "VALIDATION", "TEST"],
                                                        columns=list(CLASS_NAMES), fill_value=0).to_string())
    dev = split[split.SPLIT.isin(("TRAIN", "VALIDATION"))]
    print("\nROI FILE CHECK (TRAIN/VALIDATION ONLY; TEST untouched):")
    failures=[]
    for pid in dev.PTID:
        left, right = roi_paths(roi_root, pid)
        if not (left.is_file() and right.is_file()):
            failures.append((pid, str(left), str(right)))
    print(f"  Paired MRI ROIs found: {len(dev)-len(failures)} / {len(dev)}")
    for pid, l, r in failures[:4]:
        print(f"  Missing {pid}: left={l}; right={r}")
    if failures:
        print("  Fix missing ROIs before training; --roi-root can point to a different folder.")
    _, feature_cols, fp, bp = feature_tables(root, split, features_override, baseline_override)
    print(f"\nMRI baseline joblib: {bp or 'NOT FOUND'}")
    print(f"Feature CSV: {fp or 'NOT FOUND'}")
    print(f"Feature count: {len(feature_cols)}")
    print("\nTEST was not used in this audit except to report the label counts already present in the split CSV.")
    print("If ROI pairing is complete, run the same script with --train.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="Project root (normally detected automatically)")
    ap.add_argument("--audit", action="store_true", help="Audit data and paths without training (default)")
    ap.add_argument("--train", action="store_true", help="Extract MRI features and tune on TRAIN/VALIDATION")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild radiomics feature cache")
    ap.add_argument("--split", help="Custom patient split CSV path")
    ap.add_argument("--roi-root", help="Folder containing <PTID>/<PTID>_left_roi.nii.gz and right ROI")
    ap.add_argument("--features", help="Original MRI volumetric feature CSV")
    ap.add_argument("--baseline", help="Original baseline model package joblib")
    ap.add_argument("--jobs", type=int, default=2, help="Parallel training workers; Windows default 2")
    args = ap.parse_args()
    root = Path(args.root).resolve() if args.root else infer_root(__file__)
    print(f"Detected project root: {root}")
    split_path = Path(args.split).resolve() if args.split else locate_one(root, [
        "data/processed/mri_classifier/mri_classifier_split.csv",
        "data/processed/mri_classifier/patient_split.csv",
    ], "Patient-level MRI split CSV")
    roi_root = Path(args.roi_root).resolve() if args.roi_root else root / "data/processed/full_adni_hippocampus_pipeline/rois"
    if not roi_root.is_dir():
        raise FileNotFoundError(f"MRI ROI directory not found: {roi_root}\nPass --roi-root with the correct folder.")
    split = load_split(split_path)
    out = root / "data/processed/mri_classifier/radiomics_v2_experiment"
    if args.train:
        train(args, root, split, roi_root, out)
    else:
        audit(split, roi_root, root, args.features, args.baseline, split_path)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}")
        traceback.print_exc(limit=2)
        raise SystemExit(1)
