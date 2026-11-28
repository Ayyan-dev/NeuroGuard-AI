
"""
NeuroGuard AI V9

Patient-specific ventricular CSF and cortical tissue features.

TRAIN-only experiment.
No validation/test evaluation.
No deployed model replacement.

Note: Features are exploratory anatomical proxies,
not clinically validated segmentation volumes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

from nibabel.processing import resample_from_to
from scipy import ndimage as ndi

from catboost import CatBoostClassifier

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)


# =========================================================
# PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "processed"

MRI_DIR = (
    BASE
    / "full_adni_hippocampus_pipeline"
    / "registered"
)

ATLAS_PATH = (
    ROOT
    / "data"
    / "atlases"
    / "harvard_oxford_subcortical.nii.gz"
)

SPLIT_PATH = (
    BASE
    / "mri_classifier"
    / "mri_classifier_split.csv"
)

HIP_PATH = (
    BASE
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)

V6_PATH = (
    BASE
    / "mri_classifier"
    / "subcortical_v6_experiment"
    / "train_region_intensity_features.csv"
)

OUT = (
    BASE
    / "mri_classifier"
    / "ventricular_tissue_v9_experiment"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =========================================================
# CONFIGURATION
# =========================================================

HIP_COLS = [
    "LEFT_ANTERIOR_VOLUME",
    "LEFT_POSTERIOR_VOLUME",
    "LEFT_TOTAL_VOLUME",
    "RIGHT_ANTERIOR_VOLUME",
    "RIGHT_POSTERIOR_VOLUME",
    "RIGHT_TOTAL_VOLUME",
    "BILATERAL_HIPPOCAMPUS_VOLUME",
    "HIPPOCAMPUS_ASYMMETRY",
]

CLASSES = ["CN", "MCI", "AD"]
SEEDS = [42, 2026]


# =========================================================
# FROZEN TRAIN PATIENTS
# =========================================================

split = pd.read_csv(
    SPLIT_PATH,
    dtype={"PTID": str},
)

train = split.loc[
    split["SPLIT"].eq("TRAIN"),
    ["PTID", "DIAGNOSIS"],
].copy()

assert len(train) == 268
assert train.PTID.is_unique

assert train.DIAGNOSIS.value_counts().to_dict() == {
    "CN": 69,
    "MCI": 135,
    "AD": 64,
}

hip = pd.read_csv(
    HIP_PATH,
    dtype={"PTID": str},
)

v6 = pd.read_csv(
    V6_PATH,
    dtype={"PTID": str},
)

assert hip.PTID.is_unique
assert v6.PTID.is_unique

v6_cols = [
    col
    for col in v6.columns
    if col != "PTID"
]

assert len(v6_cols) == 50

data = (
    train
    .merge(
        hip[["PTID"] + HIP_COLS],
        on="PTID",
        validate="one_to_one",
    )
    .merge(
        v6,
        on="PTID",
        validate="one_to_one",
    )
)

assert len(data) == 268
assert data.PTID.is_unique

print("\nNEUROGUARD AI V9")
print("=" * 70)

print("TRAIN patients:", len(data))
print("Existing V8 features:", len(HIP_COLS) + len(v6_cols))
print("VALIDATION patients used: 0")
print("TEST patients used: 0")


# =========================================================
# ALIGN ANATOMICAL ATLAS
# =========================================================

reference_path = (
    MRI_DIR
    / f"{data.PTID.iloc[0]}_registered_to_mni.nii.gz"
)

reference = nib.load(
    str(reference_path)
)

atlas_image = nib.load(
    str(ATLAS_PATH)
)

aligned_atlas = resample_from_to(
    atlas_image,
    (
        reference.shape,
        reference.affine,
    ),
    order=0,
    mode="constant",
    cval=0,
)

labels = np.asarray(
    aligned_atlas.dataobj
).astype(np.uint8)

assert np.allclose(
    aligned_atlas.affine,
    reference.affine,
)

required_labels = [1, 2, 3, 12, 13, 14]

assert np.isin(
    required_labels,
    np.unique(labels),
).all()

# Standard Harvard-Oxford subcortical IDs.
wm_left = labels == 1
wm_right = labels == 12

gm_left = labels == 2
gm_right = labels == 13

wm_mask = wm_left | wm_right
gm_mask = gm_left | gm_right

structure = ndi.generate_binary_structure(
    3,
    2,
)

print("Atlas alignment: PASS")


# =========================================================
# VENTRICULAR SEARCH REGIONS
# =========================================================

def prepare_ventricle(label_id):

    original = labels == label_id

    positions = np.where(original)

    if len(positions[0]) < 1000:
        raise ValueError(
            f"Invalid ventricle atlas label: {label_id}"
        )

    margin = 10

    slices = tuple(
        slice(
            max(0, int(v.min()) - margin),
            min(n, int(v.max()) + margin + 1),
        )
        for v, n in zip(
            positions,
            labels.shape,
        )
    )

    core = original[slices]

    search_region = ndi.binary_dilation(
        core,
        iterations=8,
    )

    return slices, core, search_region


VENTRICLES = {
    "L": prepare_ventricle(3),
    "R": prepare_ventricle(14),
}


# =========================================================
# EXTRACT PATIENT-SPECIFIC FEATURES
# =========================================================

def extract_patient_features(ptid):

    path = (
        MRI_DIR
        / f"{ptid}_registered_to_mni.nii.gz"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    image = nib.load(
        str(path)
    )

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

    # ---------------------------------------------
    # Subject-specific tissue intensity references
    # ---------------------------------------------

    csf_reference = np.concatenate(
        [
            volume[labels == 3],
            volume[labels == 14],
        ]
    )

    csf_median = float(
        np.median(csf_reference)
    )

    gm_median = float(
        np.median(volume[gm_mask])
    )

    wm_median = float(
        np.median(volume[wm_mask])
    )

    # T1-weighted anatomical contrast expected:
    # CSF darker than gray matter,
    # gray matter darker than white matter.

    contrast_ok = (
        csf_median < gm_median < wm_median
        and wm_median - csf_median > 1e-5
    )

    qc = {
        "PTID": ptid,
        "CSF_ATLAS_MEDIAN": csf_median,
        "GM_ATLAS_MEDIAN": gm_median,
        "WM_ATLAS_MEDIAN": wm_median,
        "T1_ORDER_OK": bool(contrast_ok),
    }

    if not contrast_ok:
        return None, qc

    csf_cutoff = 0.5 * (
        csf_median + gm_median
    )

    gm_wm_cutoff = 0.5 * (
        gm_median + wm_median
    )

    features = {
        "PTID": ptid,
    }

    vent_counts = {}

    # ---------------------------------------------
    # Patient-specific ventricle CSF candidates
    # ---------------------------------------------

    for side, (
        slices,
        atlas_core,
        search_region,
    ) in VENTRICLES.items():

        patch = ndi.gaussian_filter(
            volume[slices],
            sigma=0.75,
        )

        # Low-intensity CSF candidates within
        # the atlas-guided ventricular search region.

        candidate = (
            (patch < csf_cutoff)
            & search_region
        )

        connected, number = ndi.label(
            candidate,
            structure=structure,
        )

        # Components must have meaningful support
        # inside the original atlas ventricle.

        overlap_counts = np.bincount(
            connected[atlas_core].ravel(),
            minlength=number + 1,
        )

        overlap_counts[0] = 0

        selected_components = np.flatnonzero(
            overlap_counts >= 12
        )

        if len(selected_components):
            segmented = np.isin(
                connected,
                selected_components,
            )
        else:
            segmented = np.zeros_like(
                candidate,
                dtype=bool,
            )

        count = int(
            segmented.sum()
        )

        vent_counts[side] = count

        features[
            f"{side}_VENT_CSF_PROXY_VOXELS"
        ] = float(count)

        features[
            f"{side}_VENT_CORE_LOW_SIGNAL_FRAC"
        ] = float(
            np.mean(
                patch[atlas_core] < csf_cutoff
            )
        )

        qc[
            f"{side}_VENT_PROXY_COUNT"
        ] = count

        qc[
            f"{side}_VENT_QC_OK"
        ] = bool(
            100 <= count <= 4 * int(atlas_core.sum())
        )

    left_count = vent_counts["L"]
    right_count = vent_counts["R"]

    features[
        "BILATERAL_VENT_CSF_PROXY_VOXELS"
    ] = float(
        left_count + right_count
    )

    features[
        "VENT_CSF_PROXY_ASYMMETRY"
    ] = float(
        abs(left_count - right_count)
        / max(1, left_count + right_count)
    )

    # ---------------------------------------------
    # Cortical tissue composition proxies
    # ---------------------------------------------

    for side, cortex_mask, white_mask in [
        ("L", gm_left, wm_left),
        ("R", gm_right, wm_right),
    ]:

        cortex = volume[cortex_mask]

        features[
            f"{side}_CORTEX_CSF_LIKE_FRAC"
        ] = float(
            np.mean(
                cortex < csf_cutoff
            )
        )

        features[
            f"{side}_CORTEX_GM_LIKE_FRAC"
        ] = float(
            np.mean(
                (cortex >= csf_cutoff)
                & (cortex < gm_wm_cutoff)
            )
        )

        features[
            f"{side}_WM_GM_MEDIAN_CONTRAST"
        ] = float(
            (
                np.median(volume[white_mask])
                - np.median(cortex)
            )
            / (wm_median - csf_median)
        )

    qc["VENT_QC_OK"] = bool(
        qc["L_VENT_QC_OK"]
        and qc["R_VENT_QC_OK"]
    )

    return features, qc


# =========================================================
# PROCESS TRAIN MRI SCANS
# =========================================================

feature_rows = []
qc_rows = []

print("\nExtracting V9 MRI features...")

for index, ptid in enumerate(
    data.PTID,
    start=1,
):

    features, qc = extract_patient_features(
        ptid
    )

    qc_rows.append(qc)

    if features is not None:
        feature_rows.append(features)

    if index % 25 == 0 or index == len(data):
        print(
            f"Processed {index}/{len(data)} TRAIN scans",
            flush=True,
        )


# =========================================================
# QUALITY CONTROL
# =========================================================

quality = pd.DataFrame(
    qc_rows
)

quality.to_csv(
    OUT / "train_tissue_qc.csv",
    index=False,
)

print("\nTISSUE QUALITY CONTROL")
print("=" * 70)

print(
    quality["T1_ORDER_OK"].value_counts()
)

if "VENT_QC_OK" in quality.columns:

    print(
        "Ventricle proxy QC passes:",
        int(
            quality["VENT_QC_OK"]
            .fillna(False)
            .sum()
        ),
        "/",
        len(quality),
    )

# Do not silently substitute invented anatomical
# volumes when the MRI tissue contrast is invalid.

if len(feature_rows) != len(data):

    raise RuntimeError(
        "Some MRI scans failed the expected T1 tissue "
        "contrast check. Results saved to train_tissue_qc.csv. "
        "Cross-validation was not run."
    )


# =========================================================
# SAVE V9 FEATURES
# =========================================================

v9 = pd.DataFrame(
    feature_rows
)

v9_cols = [
    col
    for col in v9.columns
    if col != "PTID"
]

v9.to_csv(
    OUT / "train_patient_specific_tissue_proxies.csv",
    index=False,
)

data = data.merge(
    v9,
    on="PTID",
    validate="one_to_one",
)

print(
    "\nNew V9 features:",
    len(v9_cols),
)


# =========================================================
# COMPARE WITH V8 CATBOOST
# =========================================================

feature_sets = {

    "V8_EXISTING_58":
        HIP_COLS + v6_cols,

    "V9_HIP_8_PLUS_TISSUE":
        HIP_COLS + v9_cols,

    "V9_ALL_PLUS_TISSUE":
        HIP_COLS + v6_cols + v9_cols,

}

y = data["DIAGNOSIS"].to_numpy()

results = []

print("\nTRAIN-ONLY MODEL COMPARISON")
print("=" * 70)

for feature_name, columns in feature_sets.items():

    X = (
        data[columns]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .to_numpy(dtype=float)
    )

    for seed in SEEDS:

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed,
        )

        # Same CatBoost settings as V8.
        # Preprocessing is fitted inside each fold.

        model = make_pipeline(
            SimpleImputer(
                strategy="median"
            ),

            CatBoostClassifier(
                iterations=250,
                depth=4,
                learning_rate=0.04,
                l2_leaf_reg=7,
                loss_function="MultiClass",
                auto_class_weights="Balanced",
                verbose=False,
                thread_count=4,
                random_seed=42,
            ),
        )

        predictions = cross_val_predict(
            model,
            X,
            y,
            cv=cv,
            n_jobs=1,
        )

        result = {
            "FEATURES": feature_name,
            "SEED": seed,
            "N_FEATURES": len(columns),

            "ACCURACY": accuracy_score(
                y,
                predictions,
            ),

            "BALANCED_ACC": balanced_accuracy_score(
                y,
                predictions,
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
            f"{feature_name:25s} "
            f"seed={seed} "
            f"accuracy={result['ACCURACY']:.3f} "
            f"balanced={result['BALANCED_ACC']:.3f} "
            f"macroF1={result['MACRO_F1']:.3f}",
            flush=True,
        )

        if seed == SEEDS[0]:

            print(
                "Confusion matrix "
                "(CN/MCI/AD):"
            )

            print(
                confusion_matrix(
                    y,
                    predictions,
                    labels=CLASSES,
                )
            )


# =========================================================
# FINAL REPORT
# =========================================================

report = pd.DataFrame(
    results
)

report.to_csv(
    OUT / "train_cv_by_seed.csv",
    index=False,
)

summary = (
    report
    .groupby(
        "FEATURES",
        as_index=False,
    )[
        [
            "ACCURACY",
            "BALANCED_ACC",
            "MACRO_F1",
        ]
    ]
    .mean()
    .sort_values(
        "MACRO_F1",
        ascending=False,
    )
)

summary.to_csv(
    OUT / "train_cv_summary.csv",
    index=False,
)

print(
    "\nV9 TRAIN-ONLY FIVE-FOLD CV RESULTS"
)

print("=" * 70)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print("\nVALIDATION patients used: 0")
print("TEST patients used: 0")
print("Existing models modified: NO")

print(
    "\nIMPORTANT: V9 measurements are "
    "intensity-based anatomical proxies, "
    "not validated clinical segmentation volumes."
)

print("\nOutput folder:", OUT)
