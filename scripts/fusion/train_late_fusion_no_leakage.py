"""
train_late_fusion_no_leakage.py

NEUROGUARD AI - LEAKAGE-FREE LATE FUSION
=========================================

Correct protocol
----------------
1. Fit MRI model on TRAIN only.
2. Fit Clinical model on TRAIN only.
3. Generate VALIDATION probabilities.
4. Tune late-fusion weight on VALIDATION only.
5. Freeze the weight.
6. Refit both branch models on TRAIN + VALIDATION.
7. Generate TEST probabilities.
8. Apply the frozen fusion weight once on TEST.

No validation leakage.

MRI branch
----------
Gradient Boosting on 8 hippocampal features.

Clinical branch
---------------
RBF SVM on FULL_CLINICAL features.

Primary metric
--------------
Macro F1.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
)

from sklearn.ensemble import GradientBoostingClassifier

from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_SEED = 42

CLASS_ORDER = [
    "CN",
    "MCI",
    "AD",
]


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


MRI_FEATURES_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)


CLINICAL_DATA_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clinical_model"
    / "clinical_aligned_384.csv"
)


SPLIT_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mri_classifier"
    / "mri_classifier_split.csv"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "multimodal_fusion_no_leakage"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


VALIDATION_WEIGHTS_CSV = (
    OUTPUT_DIR
    / "validation_fusion_weights.csv"
)


TEST_PREDICTIONS_CSV = (
    OUTPUT_DIR
    / "test_predictions.csv"
)


CONFUSION_MATRIX_PATH = (
    OUTPUT_DIR
    / "fusion_test_confusion_matrix.png"
)


SUMMARY_JSON = (
    OUTPUT_DIR
    / "fusion_summary.json"
)


REPORT_TXT = (
    OUTPUT_DIR
    / "fusion_report.txt"
)


# =============================================================================
# FEATURE SETS
# =============================================================================

MRI_FEATURE_COLUMNS = [
    "LEFT_ANTERIOR_VOLUME",
    "LEFT_POSTERIOR_VOLUME",
    "LEFT_TOTAL_VOLUME",
    "RIGHT_ANTERIOR_VOLUME",
    "RIGHT_POSTERIOR_VOLUME",
    "RIGHT_TOTAL_VOLUME",
    "BILATERAL_HIPPOCAMPUS_VOLUME",
    "HIPPOCAMPUS_ASYMMETRY",
]


CLINICAL_NUMERIC = [
    "MMSCORE",
    "CDGLOBAL",
    "CDRSB",
    "PTEDUCAT",
]


CLINICAL_CATEGORICAL = [
    "GENOTYPE",

    "PTGENDER",
    "PTRACCAT",
    "PTETHCAT",
    "PTMARRY",

    "FHQMOMAD",
    "FHQDADAD",
    "FHQSIB",

    "MH4CARD",
    "MH9ENDO",
    "MH2NEURL",
    "MH3HEAD",
    "MHPSYCH",
]


CLINICAL_FEATURE_COLUMNS = (
    CLINICAL_NUMERIC
    +
    CLINICAL_CATEGORICAL
)


# =============================================================================
# MODEL HYPERPARAMETERS
#
# Use the hyperparameters already selected by prior TRAIN/CV experiments.
# Do NOT retune them here.
# =============================================================================

MRI_MODEL_PARAMS = {
    "n_estimators": 150,
    "learning_rate": 0.05,
    "max_depth": 3,
}


CLINICAL_SVM_PARAMS = {
    "C": 0.5,
    "gamma": 0.01,
}


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 105)
    print(text)
    print("=" * 105)


def calculate_metrics(
    y_true,
    y_pred,
):

    return {

        "accuracy":
            accuracy_score(
                y_true,
                y_pred,
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                y_pred,
            ),

        "macro_f1":
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),

        "weighted_f1":
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            ),
    }


def align_probabilities(
    probabilities,
    model_classes,
):

    model_classes = list(
        model_classes
    )


    aligned = np.zeros(
        (
            probabilities.shape[0],
            len(
                CLASS_ORDER
            ),
        ),
        dtype=np.float64,
    )


    for target_index, label in enumerate(
        CLASS_ORDER
    ):

        if label not in model_classes:

            raise RuntimeError(
                f"Missing class {label} "
                f"in model classes {model_classes}"
            )


        source_index = model_classes.index(
            label
        )


        aligned[
            :,
            target_index
        ] = probabilities[
            :,
            source_index
        ]


    return aligned


def predictions_from_probabilities(
    probabilities,
):

    indices = np.argmax(
        probabilities,
        axis=1,
    )


    return np.array(
        CLASS_ORDER
    )[
        indices
    ]


# =============================================================================
# CLINICAL PREPROCESSOR
# =============================================================================

def build_clinical_model():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                ),
            ),

            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )


    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                ),
            ),

            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )


    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                CLINICAL_NUMERIC,
            ),

            (
                "categorical",
                categorical_pipeline,
                CLINICAL_CATEGORICAL,
            ),
        ],
        remainder="drop",
    )


    model = Pipeline(
        steps=[
            (
                "preprocess",
                preprocessor,
            ),

            (
                "model",
                SVC(
                    kernel="rbf",
                    C=CLINICAL_SVM_PARAMS[
                        "C"
                    ],
                    gamma=CLINICAL_SVM_PARAMS[
                        "gamma"
                    ],
                    class_weight="balanced",
                    probability=True,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


    return model


# =============================================================================
# MRI MODEL
# =============================================================================

def build_mri_model():

    return GradientBoostingClassifier(
        random_state=RANDOM_SEED,
        n_estimators=MRI_MODEL_PARAMS[
            "n_estimators"
        ],
        learning_rate=MRI_MODEL_PARAMS[
            "learning_rate"
        ],
        max_depth=MRI_MODEL_PARAMS[
            "max_depth"
        ],
    )


# =============================================================================
# LOAD DATA
# =============================================================================

heading(
    "LOADING DATA"
)


mri_df = pd.read_csv(
    MRI_FEATURES_CSV
)


clinical_df = pd.read_csv(
    CLINICAL_DATA_CSV
)


split_df = pd.read_csv(
    SPLIT_CSV
)


print(
    "MRI patients:",
    len(
        mri_df
    )
)


print(
    "Clinical patients:",
    len(
        clinical_df
    )
)


print(
    "Split rows:",
    len(
        split_df
    )
)


# =============================================================================
# NORMALIZE CLINICAL COLUMNS
# =============================================================================

for column in CLINICAL_CATEGORICAL:

    clinical_df[
        column
    ] = (
        clinical_df[
            column
        ]
        .astype("string")
        .str.strip()
    )


for column in CLINICAL_NUMERIC:

    clinical_df[
        column
    ] = pd.to_numeric(
        clinical_df[
            column
        ],
        errors="coerce",
    )


# =============================================================================
# BUILD ALIGNED TABLE
# =============================================================================

data_df = (
    split_df[
        [
            "PTID",
            "DIAGNOSIS",
            "SPLIT",
        ]
    ]
    .merge(
        mri_df[
            [
                "PTID",
            ]
            +
            MRI_FEATURE_COLUMNS
        ],
        on="PTID",
        how="inner",
        validate="one_to_one",
    )
    .merge(
        clinical_df[
            [
                "PTID",
                "VISIT_SELECTION",
                "SUBJECT_QC",
            ]
            +
            CLINICAL_FEATURE_COLUMNS
        ],
        on="PTID",
        how="inner",
        validate="one_to_one",
    )
)


if len(
    data_df
) != 384:

    raise RuntimeError(
        f"Expected 384 fusion patients, "
        f"found {len(data_df)}."
    )


heading(
    "FUSION DATASET"
)


print(
    "Rows:",
    len(
        data_df
    )
)


print(
    "Unique PTIDs:",
    data_df[
        "PTID"
    ].nunique()
)


# =============================================================================
# SPLITS
# =============================================================================

train_df = data_df[
    data_df[
        "SPLIT"
    ]
    ==
    "TRAIN"
].copy()


val_df = data_df[
    data_df[
        "SPLIT"
    ]
    ==
    "VALIDATION"
].copy()


test_df = data_df[
    data_df[
        "SPLIT"
    ]
    ==
    "TEST"
].copy()


heading(
    "FROZEN SPLIT"
)


print(
    "Train:",
    len(
        train_df
    )
)


print(
    train_df[
        "DIAGNOSIS"
    ].value_counts()
)


print()


print(
    "Validation:",
    len(
        val_df
    )
)


print(
    val_df[
        "DIAGNOSIS"
    ].value_counts()
)


print()


print(
    "Test:",
    len(
        test_df
    )
)


print(
    test_df[
        "DIAGNOSIS"
    ].value_counts()
)


# =============================================================================
# TRAIN MODELS ON TRAIN ONLY
# =============================================================================

heading(
    "TRAINING BRANCH MODELS ON TRAIN ONLY"
)


mri_model_train = build_mri_model()


clinical_model_train = build_clinical_model()


X_mri_train = train_df[
    MRI_FEATURE_COLUMNS
].values


X_clinical_train = train_df[
    CLINICAL_FEATURE_COLUMNS
]


y_train = train_df[
    "DIAGNOSIS"
].values


mri_model_train.fit(
    X_mri_train,
    y_train,
)


clinical_model_train.fit(
    X_clinical_train,
    y_train,
)


print(
    "MRI model fitted on:",
    len(
        train_df
    )
)


print(
    "Clinical model fitted on:",
    len(
        train_df
    )
)


# =============================================================================
# VALIDATION PROBABILITIES
# =============================================================================

heading(
    "GENERATING CLEAN VALIDATION PROBABILITIES"
)


X_mri_val = val_df[
    MRI_FEATURE_COLUMNS
].values


X_clinical_val = val_df[
    CLINICAL_FEATURE_COLUMNS
]


y_val = val_df[
    "DIAGNOSIS"
].values


mri_val_prob_raw = mri_model_train.predict_proba(
    X_mri_val
)


clinical_val_prob_raw = clinical_model_train.predict_proba(
    X_clinical_val
)


mri_val_prob = align_probabilities(
    mri_val_prob_raw,
    mri_model_train.classes_,
)


clinical_val_prob = align_probabilities(
    clinical_val_prob_raw,
    clinical_model_train.classes_,
)


mri_val_pred = predictions_from_probabilities(
    mri_val_prob
)


clinical_val_pred = predictions_from_probabilities(
    clinical_val_prob
)


mri_val_metrics = calculate_metrics(
    y_val,
    mri_val_pred,
)


clinical_val_metrics = calculate_metrics(
    y_val,
    clinical_val_pred,
)


print(
    "MRI validation accuracy:",
    f"{mri_val_metrics['accuracy']:.4f}"
)


print(
    "MRI validation macro F1:",
    f"{mri_val_metrics['macro_f1']:.4f}"
)


print()


print(
    "Clinical validation accuracy:",
    f"{clinical_val_metrics['accuracy']:.4f}"
)


print(
    "Clinical validation macro F1:",
    f"{clinical_val_metrics['macro_f1']:.4f}"
)


# =============================================================================
# FUSION WEIGHT SEARCH
# =============================================================================

heading(
    "LEAKAGE-FREE VALIDATION FUSION WEIGHT SEARCH"
)


weight_rows = []


for mri_weight in np.arange(
    0.0,
    1.0001,
    0.05,
):

    clinical_weight = (
        1.0
        -
        mri_weight
    )


    fused_prob = (
        mri_weight
        *
        mri_val_prob
        +
        clinical_weight
        *
        clinical_val_prob
    )


    fused_pred = predictions_from_probabilities(
        fused_prob
    )


    result = calculate_metrics(
        y_val,
        fused_pred,
    )


    weight_rows.append(
        {

            "MRI_WEIGHT":
                round(
                    float(
                        mri_weight
                    ),
                    2,
                ),

            "CLINICAL_WEIGHT":
                round(
                    float(
                        clinical_weight
                    ),
                    2,
                ),

            "VAL_ACCURACY":
                result[
                    "accuracy"
                ],

            "VAL_BALANCED_ACCURACY":
                result[
                    "balanced_accuracy"
                ],

            "VAL_MACRO_F1":
                result[
                    "macro_f1"
                ],

            "VAL_WEIGHTED_F1":
                result[
                    "weighted_f1"
                ],
        }
    )


weights_df = pd.DataFrame(
    weight_rows
)


weights_df = weights_df.sort_values(
    by=[
        "VAL_MACRO_F1",
        "VAL_BALANCED_ACCURACY",
        "VAL_ACCURACY",
    ],
    ascending=False,
).reset_index(
    drop=True
)


weights_df.to_csv(
    VALIDATION_WEIGHTS_CSV,
    index=False,
)


print(
    weights_df.to_string(
        index=False
    )
)


# =============================================================================
# FREEZE WEIGHT
# =============================================================================

winner = weights_df.iloc[
    0
]


BEST_MRI_WEIGHT = float(
    winner[
        "MRI_WEIGHT"
    ]
)


BEST_CLINICAL_WEIGHT = float(
    winner[
        "CLINICAL_WEIGHT"
    ]
)


heading(
    "FROZEN FUSION WEIGHT"
)


print(
    "MRI weight:",
    f"{BEST_MRI_WEIGHT:.2f}"
)


print(
    "Clinical weight:",
    f"{BEST_CLINICAL_WEIGHT:.2f}"
)


print(
    "Validation accuracy:",
    f"{winner['VAL_ACCURACY']:.4f}"
)


print(
    "Validation balanced accuracy:",
    f"{winner['VAL_BALANCED_ACCURACY']:.4f}"
)


print(
    "Validation macro F1:",
    f"{winner['VAL_MACRO_F1']:.4f}"
)


# =============================================================================
# RETRAIN BOTH BRANCHES ON TRAIN + VALIDATION
# =============================================================================

heading(
    "REFITTING BRANCH MODELS ON TRAIN + VALIDATION"
)


train_val_df = pd.concat(
    [
        train_df,
        val_df,
    ],
    ignore_index=True,
)


mri_model_final = build_mri_model()


clinical_model_final = build_clinical_model()


X_mri_train_val = train_val_df[
    MRI_FEATURE_COLUMNS
].values


X_clinical_train_val = train_val_df[
    CLINICAL_FEATURE_COLUMNS
]


y_train_val = train_val_df[
    "DIAGNOSIS"
].values


mri_model_final.fit(
    X_mri_train_val,
    y_train_val,
)


clinical_model_final.fit(
    X_clinical_train_val,
    y_train_val,
)


print(
    "Final branch training patients:",
    len(
        train_val_df
    )
)


# =============================================================================
# HELD-OUT TEST PROBABILITIES
# =============================================================================

heading(
    "GENERATING HELD-OUT TEST PROBABILITIES"
)


X_mri_test = test_df[
    MRI_FEATURE_COLUMNS
].values


X_clinical_test = test_df[
    CLINICAL_FEATURE_COLUMNS
]


y_test = test_df[
    "DIAGNOSIS"
].values


mri_test_prob = align_probabilities(

    mri_model_final.predict_proba(
        X_mri_test
    ),

    mri_model_final.classes_,
)


clinical_test_prob = align_probabilities(

    clinical_model_final.predict_proba(
        X_clinical_test
    ),

    clinical_model_final.classes_,
)


# =============================================================================
# BRANCH PREDICTIONS
# =============================================================================

mri_test_pred = predictions_from_probabilities(
    mri_test_prob
)


clinical_test_pred = predictions_from_probabilities(
    clinical_test_prob
)


mri_test_metrics = calculate_metrics(
    y_test,
    mri_test_pred,
)


clinical_test_metrics = calculate_metrics(
    y_test,
    clinical_test_pred,
)


# =============================================================================
# FINAL FUSION
# =============================================================================

fused_test_prob = (

    BEST_MRI_WEIGHT
    *
    mri_test_prob

    +

    BEST_CLINICAL_WEIGHT
    *
    clinical_test_prob
)


fused_test_pred = predictions_from_probabilities(
    fused_test_prob
)


fusion_test_metrics = calculate_metrics(
    y_test,
    fused_test_pred,
)


# =============================================================================
# TEST SUMMARY
# =============================================================================

heading(
    "FINAL HELD-OUT TEST RESULTS"
)


print(
    "MRI ONLY"
)


print(
    "Accuracy:",
    f"{mri_test_metrics['accuracy']:.4f}"
)


print(
    "Balanced accuracy:",
    f"{mri_test_metrics['balanced_accuracy']:.4f}"
)


print(
    "Macro F1:",
    f"{mri_test_metrics['macro_f1']:.4f}"
)


print()


print(
    "CLINICAL ONLY"
)


print(
    "Accuracy:",
    f"{clinical_test_metrics['accuracy']:.4f}"
)


print(
    "Balanced accuracy:",
    f"{clinical_test_metrics['balanced_accuracy']:.4f}"
)


print(
    "Macro F1:",
    f"{clinical_test_metrics['macro_f1']:.4f}"
)


print()


print(
    "FUSED"
)


print(
    "MRI weight:",
    f"{BEST_MRI_WEIGHT:.2f}"
)


print(
    "Clinical weight:",
    f"{BEST_CLINICAL_WEIGHT:.2f}"
)


print(
    "Accuracy:",
    f"{fusion_test_metrics['accuracy']:.4f}"
)


print(
    "Balanced accuracy:",
    f"{fusion_test_metrics['balanced_accuracy']:.4f}"
)


print(
    "Macro F1:",
    f"{fusion_test_metrics['macro_f1']:.4f}"
)


print(
    "Weighted F1:",
    f"{fusion_test_metrics['weighted_f1']:.4f}"
)


# =============================================================================
# CLASSIFICATION REPORT
# =============================================================================

heading(
    "FUSION CLASSIFICATION REPORT"
)


report = classification_report(
    y_test,
    fused_test_pred,
    labels=CLASS_ORDER,
    target_names=CLASS_ORDER,
    digits=4,
    zero_division=0,
)


print(
    report
)


# =============================================================================
# CONFUSION MATRIX
# =============================================================================

matrix = confusion_matrix(
    y_test,
    fused_test_pred,
    labels=CLASS_ORDER,
)


heading(
    "FUSION CONFUSION MATRIX"
)


print(
    matrix
)


# =============================================================================
# SAVE PREDICTIONS
# =============================================================================

prediction_df = test_df[
    [
        "PTID",
        "DIAGNOSIS",
        "SUBJECT_QC",
        "VISIT_SELECTION",
    ]
].copy()


prediction_df[
    "MRI_P_CN"
] = mri_test_prob[
    :,
    0
]


prediction_df[
    "MRI_P_MCI"
] = mri_test_prob[
    :,
    1
]


prediction_df[
    "MRI_P_AD"
] = mri_test_prob[
    :,
    2
]


prediction_df[
    "CLINICAL_P_CN"
] = clinical_test_prob[
    :,
    0
]


prediction_df[
    "CLINICAL_P_MCI"
] = clinical_test_prob[
    :,
    1
]


prediction_df[
    "CLINICAL_P_AD"
] = clinical_test_prob[
    :,
    2
]


prediction_df[
    "FUSED_P_CN"
] = fused_test_prob[
    :,
    0
]


prediction_df[
    "FUSED_P_MCI"
] = fused_test_prob[
    :,
    1
]


prediction_df[
    "FUSED_P_AD"
] = fused_test_prob[
    :,
    2
]


prediction_df[
    "MRI_PREDICTION"
] = mri_test_pred


prediction_df[
    "CLINICAL_PREDICTION"
] = clinical_test_pred


prediction_df[
    "FUSED_PREDICTION"
] = fused_test_pred


prediction_df[
    "FUSED_CORRECT"
] = (
    prediction_df[
        "DIAGNOSIS"
    ]
    ==
    prediction_df[
        "FUSED_PREDICTION"
    ]
)


prediction_df.to_csv(
    TEST_PREDICTIONS_CSV,
    index=False,
)


# =============================================================================
# CONFUSION MATRIX FIGURE
# =============================================================================

fig, ax = plt.subplots(
    figsize=(
        6,
        5,
    )
)


image = ax.imshow(
    matrix
)


ax.set_title(
    "NeuroGuard AI\n"
    "Leakage-Free MRI + Clinical Fusion"
)


ax.set_xlabel(
    "Predicted"
)


ax.set_ylabel(
    "True"
)


ax.set_xticks(
    range(
        3
    )
)


ax.set_yticks(
    range(
        3
    )
)


ax.set_xticklabels(
    CLASS_ORDER
)


ax.set_yticklabels(
    CLASS_ORDER
)


for i in range(
    3
):

    for j in range(
        3
    ):

        ax.text(
            j,
            i,
            str(
                matrix[
                    i,
                    j
                ]
            ),
            ha="center",
            va="center",
        )


fig.colorbar(
    image,
    ax=ax,
)


fig.tight_layout()


plt.savefig(
    CONFUSION_MATRIX_PATH,
    dpi=180,
    bbox_inches="tight",
)


plt.close(
    fig
)


# =============================================================================
# SAVE FINAL BRANCH MODELS TOO
# =============================================================================

joblib.dump(
    mri_model_final,
    OUTPUT_DIR
    / "fusion_final_mri_model.joblib",
)


joblib.dump(
    clinical_model_final,
    OUTPUT_DIR
    / "fusion_final_clinical_model.joblib",
)


# =============================================================================
# SUMMARY
# =============================================================================

summary = {

    "train_patients":
        int(
            len(
                train_df
            )
        ),

    "validation_patients":
        int(
            len(
                val_df
            )
        ),

    "test_patients":
        int(
            len(
                test_df
            )
        ),

    "mri_weight":
        BEST_MRI_WEIGHT,

    "clinical_weight":
        BEST_CLINICAL_WEIGHT,

    "validation_macro_f1":
        float(
            winner[
                "VAL_MACRO_F1"
            ]
        ),

    "mri_test_accuracy":
        float(
            mri_test_metrics[
                "accuracy"
            ]
        ),

    "mri_test_macro_f1":
        float(
            mri_test_metrics[
                "macro_f1"
            ]
        ),

    "clinical_test_accuracy":
        float(
            clinical_test_metrics[
                "accuracy"
            ]
        ),

    "clinical_test_macro_f1":
        float(
            clinical_test_metrics[
                "macro_f1"
            ]
        ),

    "fusion_test_accuracy":
        float(
            fusion_test_metrics[
                "accuracy"
            ]
        ),

    "fusion_test_balanced_accuracy":
        float(
            fusion_test_metrics[
                "balanced_accuracy"
            ]
        ),

    "fusion_test_macro_f1":
        float(
            fusion_test_metrics[
                "macro_f1"
            ]
        ),

    "fusion_test_weighted_f1":
        float(
            fusion_test_metrics[
                "weighted_f1"
            ]
        ),
}


with open(
    SUMMARY_JSON,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=2,
    )


# =============================================================================
# REPORT
# =============================================================================

with open(
    REPORT_TXT,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "NEUROGUARD AI - LEAKAGE-FREE LATE FUSION\n"
    )

    file.write(
        "=" * 80
        +
        "\n\n"
    )


    file.write(
        f"MRI weight: "
        f"{BEST_MRI_WEIGHT:.2f}\n"
    )


    file.write(
        f"Clinical weight: "
        f"{BEST_CLINICAL_WEIGHT:.2f}\n\n"
    )


    file.write(
        f"Validation macro F1: "
        f"{winner['VAL_MACRO_F1']:.4f}\n\n"
    )


    file.write(
        f"MRI test accuracy: "
        f"{mri_test_metrics['accuracy']:.4f}\n"
    )


    file.write(
        f"MRI test macro F1: "
        f"{mri_test_metrics['macro_f1']:.4f}\n\n"
    )


    file.write(
        f"Clinical test accuracy: "
        f"{clinical_test_metrics['accuracy']:.4f}\n"
    )


    file.write(
        f"Clinical test macro F1: "
        f"{clinical_test_metrics['macro_f1']:.4f}\n\n"
    )


    file.write(
        f"Fusion test accuracy: "
        f"{fusion_test_metrics['accuracy']:.4f}\n"
    )


    file.write(
        f"Fusion test macro F1: "
        f"{fusion_test_metrics['macro_f1']:.4f}\n\n"
    )


    file.write(
        report
    )


# =============================================================================
# FINAL
# =============================================================================

heading(
    "LEAKAGE-FREE LATE FUSION COMPLETE"
)


print(
    "Frozen MRI weight:",
    f"{BEST_MRI_WEIGHT:.2f}"
)


print(
    "Frozen clinical weight:",
    f"{BEST_CLINICAL_WEIGHT:.2f}"
)


print()


print(
    "Fusion test accuracy:",
    f"{fusion_test_metrics['accuracy']:.4f}"
)


print(
    "Fusion test macro F1:",
    f"{fusion_test_metrics['macro_f1']:.4f}"
)


print()


print(
    "Weight search:"
)

print(
    VALIDATION_WEIGHTS_CSV
)


print()


print(
    "Test predictions:"
)

print(
    TEST_PREDICTIONS_CSV
)


print()


print(
    "Confusion matrix:"
)

print(
    CONFUSION_MATRIX_PATH
)


print()


print(
    "Leakage-free fusion experiment complete!"
)