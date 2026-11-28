
"""NeuroGuard AI V6: TRAIN-only subcortical MRI feature experiment.

Does not evaluate validation/test or replace deployed models.
Fixed atlas ROIs are sampling regions, NOT patient-specific volumes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

from nibabel.processing import resample_from_to

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier


ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "data" / "processed"

MRI_DIR = (
    PROCESSED
    / "full_adni_hippocampus_pipeline"
    / "registered"
)

ATLAS_FILE = (
    ROOT
    / "data"
    / "atlases"
    / "harvard_oxford_subcortical.nii.gz"
)

SPLIT_FILE = (
    PROCESSED
    / "mri_classifier"
    / "mri_classifier_split.csv"
)

HIP_FILE = (
    PROCESSED
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)

OUT = (
    PROCESSED
    / "mri_classifier"
    / "subcortical_v6_experiment"
)

OUT.mkdir(parents=True, exist_ok=True)


HIP_FEATURES = [
    "LEFT_ANTERIOR_VOLUME",
    "LEFT_POSTERIOR_VOLUME",
    "LEFT_TOTAL_VOLUME",
    "RIGHT_ANTERIOR_VOLUME",
    "RIGHT_POSTERIOR_VOLUME",
    "RIGHT_TOTAL_VOLUME",
    "BILATERAL_HIPPOCAMPUS_VOLUME",
    "HIPPOCAMPUS_ASYMMETRY",
]

# Standard Harvard-Oxford subcortical labels.
REGIONS = {
    "LEFT_VENTRICLE": 3,
    "RIGHT_VENTRICLE": 14,
    "LEFT_HIPPOCAMPUS": 9,
    "RIGHT_HIPPOCAMPUS": 19,
    "LEFT_THALAMUS": 4,
    "RIGHT_THALAMUS": 15,
    "LEFT_CAUDATE": 5,
    "RIGHT_CAUDATE": 16,
    "LEFT_CORTEX": 2,
    "RIGHT_CORTEX": 13,
}

CLASSES = ["CN", "MCI", "AD"]


# =========================================================
# FROZEN TRAIN SPLIT
# =========================================================

split = pd.read_csv(
    SPLIT_FILE,
    dtype={"PTID": str},
)

train = split.loc[
    split["SPLIT"].eq("TRAIN"),
    ["PTID", "DIAGNOSIS"],
].copy()

assert len(train) == 268
assert train.PTID.is_unique
assert set(train.DIAGNOSIS) == set(CLASSES)

hip = pd.read_csv(
    HIP_FILE,
    dtype={"PTID": str},
)

assert hip.PTID.is_unique

train = train.merge(
    hip[["PTID"] + HIP_FEATURES],
    on="PTID",
    how="left",
    validate="one_to_one",
)

assert train[HIP_FEATURES].notna().all().all()

print("TRAIN patients:", len(train))


# =========================================================
# ALIGN ATLAS ONCE
# =========================================================

first_ptid = train.iloc[0]["PTID"]

reference = nib.load(
    str(
        MRI_DIR
        / f"{first_ptid}_registered_to_mni.nii.gz"
    )
)

atlas = nib.load(str(ATLAS_FILE))

aligned = resample_from_to(
    atlas,
    (reference.shape, reference.affine),
    order=0,
    mode="constant",
    cval=0,
)

labels = np.rint(
    np.asanyarray(aligned.dataobj)
).astype(np.uint8)

region_masks = {
    name: labels == label_id
    for name, label_id in REGIONS.items()
}

# White-matter reference for within-scan normalization.
wm_mask = (labels == 1) | (labels == 12)

assert wm_mask.sum() > 1000

for name, mask in region_masks.items():
    assert mask.sum() > 100, f"Missing atlas region: {name}"

print("Atlas successfully aligned.")
print("Regions:", len(region_masks))


# =========================================================
# PATIENT-SPECIFIC MRI INTENSITY FEATURES
# =========================================================

records = []

for index, row in enumerate(
    train.itertuples(index=False),
    start=1,
):

    ptid = row.PTID

    path = (
        MRI_DIR
        / f"{ptid}_registered_to_mni.nii.gz"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    image = nib.load(str(path))

    if (
        image.shape != reference.shape
        or not np.allclose(
            image.affine,
            reference.affine,
            atol=1e-3,
        )
    ):
        raise ValueError(
            f"MRI grid mismatch: {ptid}"
        )

    volume = image.get_fdata(
        dtype=np.float32
    )

    if not np.isfinite(volume).all():
        raise ValueError(
            f"Invalid MRI intensities: {ptid}"
        )

    # Per-patient white-matter intensity normalization.
    white_matter = volume[wm_mask]

    wm_p10, wm_p25, wm_median, wm_p75, wm_p90 = (
        np.percentile(
            white_matter,
            [10, 25, 50, 75, 90],
        )
    )

    wm_scale = float(wm_p75 - wm_p25)

    if not np.isfinite(wm_scale) or wm_scale < 1e-6:
        raise ValueError(
            f"Invalid white-matter reference: {ptid}"
        )

    features = {"PTID": ptid}

    for region_name, mask in region_masks.items():

        values = volume[mask]

        p10, median, p90 = np.percentile(
            values,
            [10, 50, 90],
        )

        features[
            f"{region_name}_MEDIAN_REL_WM"
        ] = float(
            (median - wm_median) / wm_scale
        )

        features[
            f"{region_name}_P10_REL_WM"
        ] = float(
            (p10 - wm_median) / wm_scale
        )

        features[
            f"{region_name}_P90_REL_WM"
        ] = float(
            (p90 - wm_median) / wm_scale
        )

        features[
            f"{region_name}_IQR80_REL_WM"
        ] = float(
            (p90 - p10) / wm_scale
        )

        features[
            f"{region_name}_FRAC_BELOW_WM_P10"
        ] = float(
            np.mean(values < wm_p10)
        )

    records.append(features)

    if index % 25 == 0 or index == len(train):
        print(
            f"Extracted: {index}/{len(train)} TRAIN scans",
            flush=True,
        )


# =========================================================
# SAVE TRAIN FEATURES
# =========================================================

regional_features = pd.DataFrame.from_records(
    records
)

assert regional_features.PTID.is_unique
assert len(regional_features) == len(train)

regional_features.to_csv(
    OUT / "train_region_intensity_features.csv",
    index=False,
)

data = train.merge(
    regional_features,
    on="PTID",
    validate="one_to_one",
)

new_features = [
    col
    for col in regional_features.columns
    if col != "PTID"
]

y = data["DIAGNOSIS"].to_numpy()

print("\nNew MRI intensity features:", len(new_features))


# =========================================================
# TRAIN-ONLY CROSS-VALIDATION
# =========================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

feature_sets = {
    "ORIGINAL_8": HIP_FEATURES,

    "ATLAS_INTENSITY_ONLY": new_features,

    "ORIGINAL_8_PLUS_ATLAS_INTENSITY": (
        HIP_FEATURES + new_features
    ),
}

models = {
    "LOGREG_BALANCED": lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
        ),
    ),

    "SVM_RBF_BALANCED": lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SVC(
            C=1.0,
            gamma="scale",
            class_weight="balanced",
        ),
    ),

    "EXTRA_TREES": lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=250,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    ),
}

results = []

# Majority-class reference.
majority_pred = np.repeat("MCI", len(y))

results.append({
    "FEATURES": "MAJORITY_MCI",
    "MODEL": "BASELINE",
    "ACCURACY": accuracy_score(y, majority_pred),
    "BALANCED_ACC": balanced_accuracy_score(
        y, majority_pred
    ),
    "MACRO_F1": f1_score(
        y,
        majority_pred,
        labels=CLASSES,
        average="macro",
    ),
})

for feature_set_name, columns in feature_sets.items():

    X = data[columns].to_numpy(dtype=np.float64)

    for model_name, build_model in models.items():

        predictions = cross_val_predict(
            build_model(),
            X,
            y,
            cv=cv,
            n_jobs=1,
        )

        result = {
            "FEATURES": feature_set_name,
            "MODEL": model_name,
            "ACCURACY": accuracy_score(
                y, predictions
            ),
            "BALANCED_ACC": balanced_accuracy_score(
                y, predictions
            ),
            "MACRO_F1": f1_score(
                y,
                predictions,
                labels=CLASSES,
                average="macro",
            ),
        }

        results.append(result)

        print(
            f"{feature_set_name:33} "
            f"{model_name:18} "
            f"accuracy={result['ACCURACY']:.3f} "
            f"balanced={result['BALANCED_ACC']:.3f} "
            f"macroF1={result['MACRO_F1']:.3f}",
            flush=True,
        )


# =========================================================
# REPORT
# =========================================================

report = pd.DataFrame(results).sort_values(
    "MACRO_F1",
    ascending=False,
)

report.to_csv(
    OUT / "train_only_cv_results.csv",
    index=False,
)

print("\nTRAIN-ONLY FIVE-FOLD CV RESULTS")
print("=" * 75)

print(
    report.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)

print("\nOutput folder:", OUT)
print("VALIDATION patients used: 0")
print("TEST patients used: 0")
print("Existing deployed models modified: NO")
print(
    "Note: atlas sampling regions are fixed; "
    "features describe MRI intensities, not "
    "patient-specific anatomical volumes."
)
