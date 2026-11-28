
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "data" / "processed"

SPLIT = (
    BASE / "mri_classifier"
    / "mri_classifier_split.csv"
)

HIP = (
    BASE / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)

INTENSITY = (
    BASE / "mri_classifier"
    / "subcortical_v6_experiment"
    / "train_region_intensity_features.csv"
)

OUT = (
    BASE / "mri_classifier"
    / "catboost_v8_experiment"
)

OUT.mkdir(parents=True, exist_ok=True)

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


# ---------------------------------------------------------
# TRAIN PATIENTS ONLY
# ---------------------------------------------------------

split = pd.read_csv(
    SPLIT,
    dtype={"PTID": str},
)

train = split.loc[
    split.SPLIT.eq("TRAIN"),
    ["PTID", "DIAGNOSIS"],
].copy()

hip = pd.read_csv(
    HIP,
    dtype={"PTID": str},
)

regional = pd.read_csv(
    INTENSITY,
    dtype={"PTID": str},
)

assert len(train) == 268
assert train.PTID.is_unique
assert hip.PTID.is_unique
assert regional.PTID.is_unique

regional_cols = [
    c for c in regional.columns
    if c != "PTID"
]

features = HIP_COLS + regional_cols

data = (
    train
    .merge(
        hip[["PTID"] + HIP_COLS],
        on="PTID",
        validate="one_to_one",
    )
    .merge(
        regional,
        on="PTID",
        validate="one_to_one",
    )
)

assert len(data) == 268
assert len(features) == 58

X = (
    data[features]
    .replace([np.inf, -np.inf], np.nan)
    .to_numpy(dtype=float)
)

y = data.DIAGNOSIS.to_numpy()


# ---------------------------------------------------------
# CATBOOST TRAINING MODES
# ---------------------------------------------------------

def build_model(mode):

    preparation = [
        SimpleImputer(strategy="median"),
        VarianceThreshold(),
    ]

    if mode == "SELECT_24":
        preparation.append(
            SelectKBest(
                score_func=f_classif,
                k=24,
            )
        )

    return make_pipeline(
        *preparation,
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


# ---------------------------------------------------------
# IDENTICAL TRAIN-ONLY CV FOLDS
# ---------------------------------------------------------

results = []
predictions = {}

print("\nNEUROGUARD AI - CATBOOST V8")
print("=" * 70)
print("TRAIN patients:", len(data))
print("Features:", X.shape[1])
print("VALIDATION patients used: 0")
print("TEST patients used: 0")

for mode in ["SELECT_24", "ALL_58"]:

    for seed in SEEDS:

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed,
        )

        model = build_model(mode)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Features .* are constant",
            )

            pred = cross_val_predict(
                model,
                X,
                y,
                cv=cv,
                n_jobs=1,
            )

        predictions[(mode, seed)] = pred

        result = {
            "MODE": mode,
            "SEED": seed,
            "ACCURACY": accuracy_score(y, pred),
            "BALANCED_ACC": balanced_accuracy_score(
                y, pred
            ),
            "MACRO_F1": f1_score(
                y,
                pred,
                labels=CLASSES,
                average="macro",
            ),
        }

        results.append(result)

        print(
            f"{mode:12} seed={seed} "
            f"acc={result['ACCURACY']:.4f} "
            f"balanced={result['BALANCED_ACC']:.4f} "
            f"macroF1={result['MACRO_F1']:.4f}",
            flush=True,
        )


# ---------------------------------------------------------
# FINAL REPORT
# ---------------------------------------------------------

report = pd.DataFrame(results)

report.to_csv(
    OUT / "cv_results_by_seed.csv",
    index=False,
)

summary = (
    report
    .groupby("MODE", as_index=False)[
        ["ACCURACY", "BALANCED_ACC", "MACRO_F1"]
    ]
    .mean()
    .sort_values(
        "MACRO_F1",
        ascending=False,
    )
)

summary.to_csv(
    OUT / "cv_mean_results.csv",
    index=False,
)

print("\nV8 TRAIN-ONLY CV RESULTS")
print("=" * 70)

print(
    summary.to_string(
        index=False,
        float_format=lambda v: f"{v:.4f}",
    )
)

for mode in ["SELECT_24", "ALL_58"]:

    pred = predictions[(mode, SEEDS[0])]

    print("\nMODE:", mode)

    print(
        confusion_matrix(
            y,
            pred,
            labels=CLASSES,
        )
    )

    print(
        classification_report(
            y,
            pred,
            labels=CLASSES,
            digits=3,
            zero_division=0,
        )
    )

print("\nExisting models modified: NO")
print("VALIDATION patients used: 0")
print("TEST patients used: 0")
print("Results:", OUT)
