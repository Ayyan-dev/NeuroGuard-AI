"""
train_late_fusion.py

NEUROGUARD AI - LATE PROBABILITY FUSION
=======================================

Branches
--------
1. MRI classifier
   Gradient Boosting on 8 hippocampal features

2. Clinical classifier
   RBF SVM on full clinical feature set

Fusion
------
Weighted probability averaging:

    P_final =
        alpha * P_MRI
        +
        (1 - alpha) * P_CLINICAL

alpha is selected ONLY on the validation set.

Then the selected alpha is frozen and evaluated once on TEST.

Primary metric:
    Macro F1
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLASS_ORDER = [
    "CN",
    "MCI",
    "AD",
]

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


# =============================================================================
# PATHS
# =============================================================================

MRI_MODEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mri_classifier"
    / "best_mri_classifier.joblib"
)

CLINICAL_MODEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clinical_model"
    / "training"
    / "final_clinical_classifier.joblib"
)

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
    / "multimodal_fusion"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

VALIDATION_RESULTS_CSV = (
    OUTPUT_DIR
    / "fusion_validation_weights.csv"
)

TEST_PREDICTIONS_CSV = (
    OUTPUT_DIR
    / "fusion_test_predictions.csv"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "fusion_summary.json"
)

REPORT_TXT = (
    OUTPUT_DIR
    / "fusion_report.txt"
)

CONFUSION_MATRIX_PATH = (
    OUTPUT_DIR
    / "fusion_test_confusion_matrix.png"
)


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 105)
    print(text)
    print("=" * 105)


def metrics(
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
    }


def align_probability_columns(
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
                f"Model does not contain class {label}. "
                f"Classes: {model_classes}"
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


# =============================================================================
# LOAD MODELS
# =============================================================================

heading(
    "LOADING FROZEN MODELS"
)

mri_package = joblib.load(
    MRI_MODEL_PATH
)

clinical_package = joblib.load(
    CLINICAL_MODEL_PATH
)


mri_model = mri_package[
    "model"
]

clinical_model = clinical_package[
    "model"
]


print(
    "MRI model:",
    mri_package.get(
        "model_name",
        type(
            mri_model
        ).__name__,
    )
)

print(
    "Clinical model:",
    clinical_package.get(
        "model_name",
        type(
            clinical_model
        ).__name__,
    )
)

print(
    "Clinical feature set:",
    clinical_package.get(
        "feature_set",
        "UNKNOWN",
    )
)


# =============================================================================
# LOAD DATA
# =============================================================================

heading(
    "LOADING ALIGNED DATA"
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
    "MRI rows:",
    len(
        mri_df
    )
)

print(
    "Clinical rows:",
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
# BUILD FUSION TABLE
# =============================================================================

base = (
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
)


clinical_columns = clinical_package[
    "all_features"
]


base = base.merge(
    clinical_df[
        [
            "PTID",
        ]
        +
        clinical_columns
        +
        [
            "VISIT_SELECTION",
            "SUBJECT_QC",
        ]
    ],
    on="PTID",
    how="inner",
    validate="one_to_one",
)


if len(
    base
) != 384:

    raise RuntimeError(
        f"Expected 384 aligned fusion patients, found {len(base)}."
    )


print(
    "Fusion patients:",
    len(
        base
    )
)


# =============================================================================
# SPLITS
# =============================================================================

train_df = base[
    base[
        "SPLIT"
    ]
    ==
    "TRAIN"
].copy()

val_df = base[
    base[
        "SPLIT"
    ]
    ==
    "VALIDATION"
].copy()

test_df = base[
    base[
        "SPLIT"
    ]
    ==
    "TEST"
].copy()


heading(
    "FROZEN FUSION SPLIT"
)

print(
    "Train:",
    len(
        train_df
    )
)

print(
    "Validation:",
    len(
        val_df
    )
)

print(
    "Test:",
    len(
        test_df
    )
)


# =============================================================================
# PROBABILITY FUNCTION
# =============================================================================

def get_probabilities(
    dataframe,
):

    # -------------------------------------------------------------------------
    # MRI
    # -------------------------------------------------------------------------

    X_mri = dataframe[
        MRI_FEATURE_COLUMNS
    ].values

    mri_prob_raw = mri_model.predict_proba(
        X_mri
    )

    mri_prob = align_probability_columns(
        mri_prob_raw,
        mri_model.classes_,
    )


    # -------------------------------------------------------------------------
    # CLINICAL
    # -------------------------------------------------------------------------

    X_clinical = dataframe[
        clinical_columns
    ]

    clinical_prob_raw = clinical_model.predict_proba(
        X_clinical
    )

    clinical_prob = align_probability_columns(
        clinical_prob_raw,
        clinical_model.classes_,
    )


    return (
        mri_prob,
        clinical_prob,
    )


# =============================================================================
# VALIDATION PROBABILITIES
# =============================================================================

heading(
    "GENERATING VALIDATION PROBABILITIES"
)

val_mri_prob, val_clinical_prob = get_probabilities(
    val_df
)

y_val = val_df[
    "DIAGNOSIS"
].values


# =============================================================================
# SINGLE-BRANCH VALIDATION
# =============================================================================

mri_val_pred = np.array(
    CLASS_ORDER
)[
    np.argmax(
        val_mri_prob,
        axis=1,
    )
]

clinical_val_pred = np.array(
    CLASS_ORDER
)[
    np.argmax(
        val_clinical_prob,
        axis=1,
    )
]


mri_val_metrics = metrics(
    y_val,
    mri_val_pred,
)

clinical_val_metrics = metrics(
    y_val,
    clinical_val_pred,
)


print(
    "MRI validation macro F1:",
    f"{mri_val_metrics['macro_f1']:.4f}"
)

print(
    "Clinical validation macro F1:",
    f"{clinical_val_metrics['macro_f1']:.4f}"
)


# =============================================================================
# WEIGHT SEARCH
# =============================================================================

heading(
    "VALIDATION FUSION WEIGHT SEARCH"
)


weight_rows = []


# MRI weight = alpha
# Clinical weight = 1-alpha

for alpha in np.arange(
    0.0,
    1.0001,
    0.05,
):

    clinical_weight = (
        1.0
        -
        alpha
    )

    fused_prob = (
        alpha
        *
        val_mri_prob
        +
        clinical_weight
        *
        val_clinical_prob
    )

    pred_indices = np.argmax(
        fused_prob,
        axis=1,
    )

    predictions = np.array(
        CLASS_ORDER
    )[
        pred_indices
    ]

    result = metrics(
        y_val,
        predictions,
    )

    weight_rows.append(
        {
            "MRI_WEIGHT":
                round(
                    float(
                        alpha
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
    VALIDATION_RESULTS_CSV,
    index=False,
)


print(
    weights_df.to_string(
        index=False
    )
)


# =============================================================================
# SELECT WEIGHT
# =============================================================================

winner = weights_df.iloc[
    0
]


best_mri_weight = float(
    winner[
        "MRI_WEIGHT"
    ]
)


best_clinical_weight = float(
    winner[
        "CLINICAL_WEIGHT"
    ]
)


heading(
    "SELECTED FUSION WEIGHT"
)


print(
    "MRI weight:",
    f"{best_mri_weight:.2f}"
)


print(
    "Clinical weight:",
    f"{best_clinical_weight:.2f}"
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
# TEST PROBABILITIES
# =============================================================================

heading(
    "GENERATING HELD-OUT TEST PROBABILITIES"
)


test_mri_prob, test_clinical_prob = get_probabilities(
    test_df
)


y_test = test_df[
    "DIAGNOSIS"
].values


# =============================================================================
# INDIVIDUAL TEST MODELS
# =============================================================================

mri_test_pred = np.array(
    CLASS_ORDER
)[
    np.argmax(
        test_mri_prob,
        axis=1,
    )
]


clinical_test_pred = np.array(
    CLASS_ORDER
)[
    np.argmax(
        test_clinical_prob,
        axis=1,
    )
]


mri_test_metrics = metrics(
    y_test,
    mri_test_pred,
)


clinical_test_metrics = metrics(
    y_test,
    clinical_test_pred,
)


# =============================================================================
# FUSED TEST
# =============================================================================

fused_test_prob = (
    best_mri_weight
    *
    test_mri_prob
    +
    best_clinical_weight
    *
    test_clinical_prob
)


fused_test_indices = np.argmax(
    fused_test_prob,
    axis=1,
)


fused_test_pred = np.array(
    CLASS_ORDER
)[
    fused_test_indices
]


fused_test_metrics = metrics(
    y_test,
    fused_test_pred,
)


# =============================================================================
# FINAL TEST
# =============================================================================

heading(
    "FINAL HELD-OUT FUSION TEST"
)


print(
    "MRI only"
)

print(
    "Accuracy:",
    f"{mri_test_metrics['accuracy']:.4f}"
)

print(
    "Macro F1:",
    f"{mri_test_metrics['macro_f1']:.4f}"
)


print()


print(
    "Clinical only"
)

print(
    "Accuracy:",
    f"{clinical_test_metrics['accuracy']:.4f}"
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
    f"{best_mri_weight:.2f}"
)

print(
    "Clinical weight:",
    f"{best_clinical_weight:.2f}"
)

print(
    "Accuracy:",
    f"{fused_test_metrics['accuracy']:.4f}"
)

print(
    "Balanced accuracy:",
    f"{fused_test_metrics['balanced_accuracy']:.4f}"
)

print(
    "Macro F1:",
    f"{fused_test_metrics['macro_f1']:.4f}"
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
# SAVE TEST PREDICTIONS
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
] = test_mri_prob[
    :,
    0
]

prediction_df[
    "MRI_P_MCI"
] = test_mri_prob[
    :,
    1
]

prediction_df[
    "MRI_P_AD"
] = test_mri_prob[
    :,
    2
]


prediction_df[
    "CLINICAL_P_CN"
] = test_clinical_prob[
    :,
    0
]

prediction_df[
    "CLINICAL_P_MCI"
] = test_clinical_prob[
    :,
    1
]

prediction_df[
    "CLINICAL_P_AD"
] = test_clinical_prob[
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
# SAVE CONFUSION MATRIX IMAGE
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
    "MRI + Clinical Late Fusion"
)


ax.set_xlabel(
    "Predicted"
)


ax.set_ylabel(
    "True"
)


ax.set_xticks(
    range(
        len(
            CLASS_ORDER
        )
    )
)


ax.set_yticks(
    range(
        len(
            CLASS_ORDER
        )
    )
)


ax.set_xticklabels(
    CLASS_ORDER
)


ax.set_yticklabels(
    CLASS_ORDER
)


for i in range(
    len(
        CLASS_ORDER
    )
):

    for j in range(
        len(
            CLASS_ORDER
        )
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
# SUMMARY
# =============================================================================

summary = {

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

    "selected_mri_weight":
        best_mri_weight,

    "selected_clinical_weight":
        best_clinical_weight,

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
            fused_test_metrics[
                "accuracy"
            ]
        ),

    "fusion_test_balanced_accuracy":
        float(
            fused_test_metrics[
                "balanced_accuracy"
            ]
        ),

    "fusion_test_macro_f1":
        float(
            fused_test_metrics[
                "macro_f1"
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
        "NEUROGUARD AI - MRI + CLINICAL LATE FUSION\n"
    )

    file.write(
        "=" * 80
        +
        "\n\n"
    )

    file.write(
        f"MRI weight: "
        f"{best_mri_weight:.2f}\n"
    )

    file.write(
        f"Clinical weight: "
        f"{best_clinical_weight:.2f}\n\n"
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
        f"{fused_test_metrics['accuracy']:.4f}\n"
    )

    file.write(
        f"Fusion test balanced accuracy: "
        f"{fused_test_metrics['balanced_accuracy']:.4f}\n"
    )

    file.write(
        f"Fusion test macro F1: "
        f"{fused_test_metrics['macro_f1']:.4f}\n\n"
    )

    file.write(
        report
    )


# =============================================================================
# FINAL
# =============================================================================

heading(
    "LATE FUSION COMPLETE"
)


print(
    "Selected MRI weight:",
    f"{best_mri_weight:.2f}"
)


print(
    "Selected clinical weight:",
    f"{best_clinical_weight:.2f}"
)


print()


print(
    "Fusion test accuracy:",
    f"{fused_test_metrics['accuracy']:.4f}"
)


print(
    "Fusion test macro F1:",
    f"{fused_test_metrics['macro_f1']:.4f}"
)


print()


print(
    "Validation weight table:"
)

print(
    VALIDATION_RESULTS_CSV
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
    "Late multimodal fusion experiment complete!"
)