
"""NeuroGuard AI V7: TRAIN-only MRI model comparison.

Compares alternative classifiers with V5 shape and V6 intensity
features. Does not access validation/test or replace saved models.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from pandas.api.types import is_numeric_dtype

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
)
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    f_classif,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False


# =========================================================
# PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "processed"

SPLIT = (
    BASE
    / "mri_classifier"
    / "mri_classifier_split.csv"
)

HIP = (
    BASE
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)

SHAPES = (
    BASE
    / "mri_classifier"
    / "atlas_shape_v5_experiment"
    / "development_shape_features.csv"
)

INTENSITIES = (
    BASE
    / "mri_classifier"
    / "subcortical_v6_experiment"
    / "train_region_intensity_features.csv"
)

OUTPUT = (
    BASE
    / "mri_classifier"
    / "model_comparison_v7"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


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
# LOAD TRAIN DATA ONLY
# =========================================================

split = pd.read_csv(
    SPLIT,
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
    HIP,
    dtype={"PTID": str},
)

shapes = pd.read_csv(
    SHAPES,
    dtype={"PTID": str},
)

intensities = pd.read_csv(
    INTENSITIES,
    dtype={"PTID": str},
)

for name, frame in [
    ("HIP", hip),
    ("V5", shapes),
    ("V6", intensities),
]:
    if not frame.PTID.is_unique:
        raise ValueError(
            f"Duplicate patient IDs in {name}"
        )


# =========================================================
# SELECT SAFE FEATURE COLUMNS
# =========================================================

# Include numeric anatomical shape features.
# Exclude diagnosis, split, IDs and text QC flags.

shape_cols = [
    col
    for col in shapes.columns
    if col.startswith(
        ("left_", "right_", "bilateral_")
    )
    and is_numeric_dtype(shapes[col])
]

intensity_cols = [
    col
    for col in intensities.columns
    if col != "PTID"
]

if not shape_cols:
    raise ValueError(
        "No numeric V5 shape features found."
    )

if len(intensity_cols) != 50:
    raise ValueError(
        "Expected 50 V6 intensity features, "
        f"found {len(intensity_cols)}."
    )


# =========================================================
# MERGE TRAIN PATIENTS
# =========================================================

data = (
    train
    .merge(
        hip[["PTID"] + HIP_COLS],
        on="PTID",
        validate="one_to_one",
    )
    .merge(
        shapes[["PTID"] + shape_cols],
        on="PTID",
        validate="one_to_one",
    )
    .merge(
        intensities[["PTID"] + intensity_cols],
        on="PTID",
        validate="one_to_one",
    )
)

assert len(data) == 268
assert data.PTID.is_unique

y = data["DIAGNOSIS"].to_numpy()


# =========================================================
# FEATURE COMBINATIONS
# =========================================================

feature_sets = {
    "ORIGINAL_8": HIP_COLS,

    "V5_VOLUME_PLUS_SHAPE": (
        HIP_COLS + shape_cols
    ),

    "V6_VOLUME_PLUS_INTENSITY": (
        HIP_COLS + intensity_cols
    ),

    "V7_ALL_MRI": (
        HIP_COLS
        + shape_cols
        + intensity_cols
    ),
}


# =========================================================
# MODEL FACTORY
# =========================================================

def build_model(name, feature_count):

    # All preprocessing is fitted inside CV folds.
    # This prevents supervised feature-selection leakage.

    pre = [
        SimpleImputer(
            strategy="median"
        ),

        VarianceThreshold(),

        SelectKBest(
            score_func=f_classif,
            k=min(24, feature_count),
        ),
    ]

    if name == "SHRINKAGE_LDA":
        return make_pipeline(
            *pre,
            StandardScaler(),
            LinearDiscriminantAnalysis(
                solver="lsqr",
                shrinkage="auto",
                priors=[1 / 3] * 3,
            ),
        )

    if name == "REG_LOGREG":
        return make_pipeline(
            *pre,
            StandardScaler(),
            LogisticRegression(
                C=0.3,
                max_iter=3000,
                class_weight="balanced",
            ),
        )

    if name == "RBF_SVM":
        return make_pipeline(
            *pre,
            StandardScaler(),
            SVC(
                C=2.0,
                gamma="scale",
                class_weight="balanced",
            ),
        )

    if name == "EXTRA_TREES":
        return make_pipeline(
            *pre,
            ExtraTreesClassifier(
                n_estimators=220,
                min_samples_leaf=3,
                max_features=0.75,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            ),
        )

    if name == "HIST_GB":
        return make_pipeline(
            *pre,
            HistGradientBoostingClassifier(
                max_iter=140,
                learning_rate=0.05,
                max_leaf_nodes=9,
                min_samples_leaf=12,
                l2_regularization=5.0,
                random_state=42,
            ),
        )

    if name == "CATBOOST":
        return make_pipeline(
            *pre,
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

    raise ValueError(
        f"Unknown model: {name}"
    )


# =========================================================
# AVAILABLE MODELS
# =========================================================

model_names = [
    "SHRINKAGE_LDA",
    "REG_LOGREG",
    "RBF_SVM",
    "EXTRA_TREES",
    "HIST_GB",
]

if HAS_CATBOOST:
    model_names.append("CATBOOST")
else:
    print(
        "CatBoost is not installed. "
        "The other five models will run."
    )
    print(
        "Optional installation: "
        "python -m pip install catboost"
    )


# =========================================================
# TRAIN-ONLY CROSS-VALIDATION
# =========================================================

print("\nNEUROGUARD AI V7")
print("=" * 70)

print("TRAIN patients:", len(data))
print("Shape features:", len(shape_cols))
print("Intensity features:", len(intensity_cols))
print("Models:", ", ".join(model_names))
print("CV random seeds:", SEEDS)

results = []

first_predictions = {}

for feature_name, columns in feature_sets.items():

    X = (
        data[columns]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .to_numpy(dtype=float)
    )

    if not np.isfinite(X).any(axis=0).all():
        raise ValueError(
            "An entire feature column is missing "
            f"in {feature_name}."
        )

    for model_name in model_names:

        seed_results = []

        for seed in SEEDS:

            cv = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=seed,
            )

            model = build_model(
                model_name,
                X.shape[1],
            )

            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Features .* are constant",
                )

                pred = np.asarray(
                    cross_val_predict(
                        model,
                        X,
                        y,
                        cv=cv,
                        n_jobs=1,
                    )
                ).ravel()

            metrics = [
                accuracy_score(
                    y, pred
                ),

                balanced_accuracy_score(
                    y, pred
                ),

                f1_score(
                    y,
                    pred,
                    labels=CLASSES,
                    average="macro",
                ),
            ]

            seed_results.append(metrics)

            if seed == SEEDS[0]:
                first_predictions[
                    (feature_name, model_name)
                ] = pred

        scores = np.asarray(
            seed_results
        )

        result = {
            "FEATURE_SET": feature_name,
            "MODEL": model_name,
            "N_FEATURES": len(columns),

            "ACCURACY": float(
                scores[:, 0].mean()
            ),

            "BALANCED_ACC": float(
                scores[:, 1].mean()
            ),

            "MACRO_F1": float(
                scores[:, 2].mean()
            ),

            "MACRO_F1_RANGE": float(
                np.ptp(scores[:, 2])
            ),
        }

        results.append(result)

        print(
            f"{feature_name:26s} "
            f"{model_name:14s} "
            f"accuracy={result['ACCURACY']:.3f} "
            f"balanced={result['BALANCED_ACC']:.3f} "
            f"macroF1={result['MACRO_F1']:.3f}",
            flush=True,
        )


# =========================================================
# REPORT
# =========================================================

report = pd.DataFrame(
    results
).sort_values(
    ["MACRO_F1", "BALANCED_ACC"],
    ascending=False,
)

report.to_csv(
    OUTPUT / "train_only_model_comparison.csv",
    index=False,
)

winner = report.iloc[0]

key = (
    winner.FEATURE_SET,
    winner.MODEL,
)

pred = first_predictions[key]


print("\nTRAIN-ONLY CV RANKING")
print("=" * 80)

print(
    report.to_string(
        index=False,
        float_format=lambda v: f"{v:.3f}",
    )
)

print("\nTOP CANDIDATE:", key)

print(
    "\nCONFUSION MATRIX "
    "(rows=actual; columns=predicted; CN/MCI/AD)"
)

print(
    confusion_matrix(
        y,
        pred,
        labels=CLASSES,
    )
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y,
        pred,
        labels=CLASSES,
        digits=3,
        zero_division=0,
    )
)

print("\nOUTPUT:")
print(
    OUTPUT / "train_only_model_comparison.csv"
)

print("\nVALIDATION patients used: 0")
print("TEST patients used: 0")
print("DEPLOYED MODEL MODIFIED: NO")

print(
    "\nNOTE: Comparing multiple models on the same "
    "training CV creates some selection optimism. "
    "Results are exploratory."
)
