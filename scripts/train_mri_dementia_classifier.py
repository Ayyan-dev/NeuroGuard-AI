"""
train_mri_dementia_classifier.py

MRI DEMENTIA CLASSIFIER
=======================

Input:
    data/processed/full_adni_hippocampus_pipeline/hippocampus_features.csv

Features:
    LEFT_ANTERIOR_VOLUME
    LEFT_POSTERIOR_VOLUME
    LEFT_TOTAL_VOLUME
    RIGHT_ANTERIOR_VOLUME
    RIGHT_POSTERIOR_VOLUME
    RIGHT_TOTAL_VOLUME
    BILATERAL_HIPPOCAMPUS_VOLUME
    HIPPOCAMPUS_ASYMMETRY

Target:
    CN / MCI / AD

Models:
    1. Logistic Regression
    2. Random Forest
    3. Gradient Boosting
    4. Support Vector Machine

Evaluation:
    - Accuracy
    - Macro F1
    - Weighted F1
    - Per-class precision / recall / F1
    - Confusion matrix

IMPORTANT:
    QC columns are NOT used as predictive features.
"""

from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
)

from sklearn.preprocessing import (
    StandardScaler,
)

from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LogisticRegression,
)

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)

from sklearn.svm import (
    SVC,
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mri_classifier"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

METRICS_CSV = (
    OUTPUT_DIR
    / "model_comparison.csv"
)

BEST_MODEL_PATH = (
    OUTPUT_DIR
    / "best_mri_classifier.joblib"
)

SPLIT_CSV = (
    OUTPUT_DIR
    / "mri_classifier_split.csv"
)

REPORT_TXT = (
    OUTPUT_DIR
    / "mri_classifier_report.txt"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "mri_classifier_summary.json"
)


# =============================================================================
# FEATURES
# =============================================================================

FEATURE_COLUMNS = [
    "LEFT_ANTERIOR_VOLUME",
    "LEFT_POSTERIOR_VOLUME",
    "LEFT_TOTAL_VOLUME",
    "RIGHT_ANTERIOR_VOLUME",
    "RIGHT_POSTERIOR_VOLUME",
    "RIGHT_TOTAL_VOLUME",
    "BILATERAL_HIPPOCAMPUS_VOLUME",
    "HIPPOCAMPUS_ASYMMETRY",
]

TARGET_COLUMN = "DIAGNOSIS"

CLASS_ORDER = [
    "CN",
    "MCI",
    "AD",
]


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 100)
    print(text)
    print("=" * 100)


def save_confusion_matrix(
    matrix,
    model_name,
):

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    image = ax.imshow(
        matrix
    )

    ax.set_title(
        f"{model_name} Confusion Matrix"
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
        matrix.shape[0]
    ):

        for j in range(
            matrix.shape[1]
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

    output_path = (
        OUTPUT_DIR
        /
        f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
    )

    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    return output_path


# =============================================================================
# LOAD DATA
# =============================================================================

heading(
    "LOADING MRI HIPPOCAMPUS FEATURE DATASET"
)


if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"Dataset not found:\n"
        f"{DATA_PATH}"
    )


df = pd.read_csv(
    DATA_PATH
)


print(
    "Rows:",
    len(
        df
    )
)


print(
    "Unique PTIDs:",
    df[
        "PTID"
    ].nunique()
)


print()


print(
    "Diagnosis counts:"
)


print(
    df[
        TARGET_COLUMN
    ].value_counts()
)


print()


print(
    "QC counts:"
)


print(
    df[
        "SUBJECT_QC"
    ].value_counts()
)


# =============================================================================
# VALIDATION
# =============================================================================

missing_columns = [
    column
    for column
    in FEATURE_COLUMNS
    +
    [
        "PTID",
        TARGET_COLUMN,
    ]
    if column not in df.columns
]


if missing_columns:

    raise RuntimeError(
        "Missing required columns:\n"
        +
        "\n".join(
            missing_columns
        )
    )


# =============================================================================
# REMOVE INVALID ROWS
# =============================================================================

working_df = df[
    [
        "PTID",
        TARGET_COLUMN,
        "LEFT_QC",
        "RIGHT_QC",
        "SUBJECT_QC",
    ]
    +
    FEATURE_COLUMNS
].copy()


for column in FEATURE_COLUMNS:

    working_df[
        column
    ] = pd.to_numeric(
        working_df[
            column
        ],
        errors="coerce",
    )


before = len(
    working_df
)


working_df = working_df.dropna(
    subset=FEATURE_COLUMNS
    +
    [
        TARGET_COLUMN
    ]
)


after = len(
    working_df
)


print()


print(
    "Rows removed because of missing/invalid values:",
    before - after
)


print(
    "Usable rows:",
    after
)


# =============================================================================
# CHECK LABELS
# =============================================================================

unexpected_labels = set(
    working_df[
        TARGET_COLUMN
    ].unique()
) - set(
    CLASS_ORDER
)


if unexpected_labels:

    raise RuntimeError(
        f"Unexpected diagnosis labels: "
        f"{unexpected_labels}"
    )


# =============================================================================
# TRAIN / VALIDATION / TEST SPLIT
# =============================================================================

heading(
    "PATIENT-LEVEL STRATIFIED SPLIT"
)


# 70% train
# 15% validation
# 15% test

train_df, temp_df = train_test_split(
    working_df,
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=working_df[
        TARGET_COLUMN
    ],
)


val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temp_df[
        TARGET_COLUMN
    ],
)


train_df = train_df.copy()

val_df = val_df.copy()

test_df = test_df.copy()


print(
    "Train:",
    len(
        train_df
    )
)


print(
    train_df[
        TARGET_COLUMN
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
        TARGET_COLUMN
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
        TARGET_COLUMN
    ].value_counts()
)


# =============================================================================
# SAVE SPLIT
# =============================================================================

train_save = train_df[
    [
        "PTID",
        TARGET_COLUMN,
    ]
].copy()

train_save[
    "SPLIT"
] = "TRAIN"


val_save = val_df[
    [
        "PTID",
        TARGET_COLUMN,
    ]
].copy()

val_save[
    "SPLIT"
] = "VALIDATION"


test_save = test_df[
    [
        "PTID",
        TARGET_COLUMN,
    ]
].copy()

test_save[
    "SPLIT"
] = "TEST"


split_df = pd.concat(
    [
        train_save,
        val_save,
        test_save,
    ],
    ignore_index=True,
)


split_df.to_csv(
    SPLIT_CSV,
    index=False,
)


# =============================================================================
# PREPARE ARRAYS
# =============================================================================

X_train = train_df[
    FEATURE_COLUMNS
].values


y_train = train_df[
    TARGET_COLUMN
].values


X_val = val_df[
    FEATURE_COLUMNS
].values


y_val = val_df[
    TARGET_COLUMN
].values


X_test = test_df[
    FEATURE_COLUMNS
].values


y_test = test_df[
    TARGET_COLUMN
].values


# =============================================================================
# MODELS
# =============================================================================

models = {

    "Logistic Regression":
        Pipeline(
            [
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    )
                ),
            ]
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
            max_depth=None,
            min_samples_leaf=2,
        ),

    "Gradient Boosting":
        GradientBoostingClassifier(
            random_state=RANDOM_SEED,
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
        ),

    "SVM":
        Pipeline(
            [
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        C=2.0,
                        gamma="scale",
                        class_weight="balanced",
                        probability=True,
                        random_state=RANDOM_SEED,
                    )
                ),
            ]
        ),
}


# =============================================================================
# TRAIN + VALIDATION COMPARISON
# =============================================================================

heading(
    "TRAINING BASELINE MRI CLASSIFIERS"
)


comparison_rows = []

trained_models = {}


for model_name, model in models.items():

    print()
    print(
        "-" * 100
    )

    print(
        model_name
    )

    print(
        "-" * 100
    )


    model.fit(
        X_train,
        y_train,
    )


    trained_models[
        model_name
    ] = model


    train_pred = model.predict(
        X_train
    )


    val_pred = model.predict(
        X_val
    )


    train_accuracy = accuracy_score(
        y_train,
        train_pred,
    )


    val_accuracy = accuracy_score(
        y_val,
        val_pred,
    )


    train_macro_f1 = f1_score(
        y_train,
        train_pred,
        average="macro",
    )


    val_macro_f1 = f1_score(
        y_val,
        val_pred,
        average="macro",
    )


    val_weighted_f1 = f1_score(
        y_val,
        val_pred,
        average="weighted",
    )


    print(
        "Train accuracy:",
        f"{train_accuracy:.4f}"
    )


    print(
        "Validation accuracy:",
        f"{val_accuracy:.4f}"
    )


    print(
        "Train macro F1:",
        f"{train_macro_f1:.4f}"
    )


    print(
        "Validation macro F1:",
        f"{val_macro_f1:.4f}"
    )


    print(
        "Validation weighted F1:",
        f"{val_weighted_f1:.4f}"
    )


    comparison_rows.append(
        {
            "MODEL":
                model_name,

            "TRAIN_ACCURACY":
                train_accuracy,

            "VALIDATION_ACCURACY":
                val_accuracy,

            "TRAIN_MACRO_F1":
                train_macro_f1,

            "VALIDATION_MACRO_F1":
                val_macro_f1,

            "VALIDATION_WEIGHTED_F1":
                val_weighted_f1,
        }
    )


# =============================================================================
# MODEL COMPARISON
# =============================================================================

comparison_df = pd.DataFrame(
    comparison_rows
)


comparison_df = comparison_df.sort_values(
    by=[
        "VALIDATION_MACRO_F1",
        "VALIDATION_ACCURACY",
    ],
    ascending=False,
).reset_index(
    drop=True
)


comparison_df.to_csv(
    METRICS_CSV,
    index=False,
)


heading(
    "VALIDATION MODEL COMPARISON"
)


print(
    comparison_df.to_string(
        index=False
    )
)


# =============================================================================
# BEST MODEL
# =============================================================================

best_model_name = comparison_df.iloc[
    0
][
    "MODEL"
]


best_model = trained_models[
    best_model_name
]


heading(
    "BEST VALIDATION MODEL"
)


print(
    "Selected:",
    best_model_name
)


# =============================================================================
# RETRAIN BEST MODEL ON TRAIN + VALIDATION
# =============================================================================

train_val_df = pd.concat(
    [
        train_df,
        val_df,
    ],
    ignore_index=True,
)


X_train_val = train_val_df[
    FEATURE_COLUMNS
].values


y_train_val = train_val_df[
    TARGET_COLUMN
].values


best_model.fit(
    X_train_val,
    y_train_val,
)


# =============================================================================
# FINAL TEST
# =============================================================================

heading(
    "FINAL HELD-OUT TEST EVALUATION"
)


test_pred = best_model.predict(
    X_test
)


test_accuracy = accuracy_score(
    y_test,
    test_pred,
)


test_macro_f1 = f1_score(
    y_test,
    test_pred,
    average="macro",
)


test_weighted_f1 = f1_score(
    y_test,
    test_pred,
    average="weighted",
)


print(
    "Best model:",
    best_model_name
)


print(
    "Test accuracy:",
    f"{test_accuracy:.4f}"
)


print(
    "Test macro F1:",
    f"{test_macro_f1:.4f}"
)


print(
    "Test weighted F1:",
    f"{test_weighted_f1:.4f}"
)


print()


report = classification_report(
    y_test,
    test_pred,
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
    test_pred,
    labels=CLASS_ORDER,
)


print(
    "Confusion matrix:"
)


print(
    matrix
)


confusion_path = save_confusion_matrix(
    matrix,
    best_model_name,
)


# =============================================================================
# TEST PREDICTIONS
# =============================================================================

prediction_df = test_df[
    [
        "PTID",
        TARGET_COLUMN,
        "SUBJECT_QC",
    ]
].copy()


prediction_df[
    "PREDICTED_DIAGNOSIS"
] = test_pred


prediction_df[
    "CORRECT"
] = (
    prediction_df[
        TARGET_COLUMN
    ]
    ==
    prediction_df[
        "PREDICTED_DIAGNOSIS"
    ]
)


prediction_path = (
    OUTPUT_DIR
    / "test_predictions.csv"
)


prediction_df.to_csv(
    prediction_path,
    index=False,
)


# =============================================================================
# PASS vs REVIEW TEST PERFORMANCE
# =============================================================================

heading(
    "TEST PERFORMANCE BY MRI QC STATUS"
)


for qc_label in [
    "PASS",
    "REVIEW",
]:

    mask = (
        test_df[
            "SUBJECT_QC"
        ].values
        ==
        qc_label
    )


    count = int(
        mask.sum()
    )


    print()


    print(
        qc_label,
        "subjects:",
        count
    )


    if count == 0:

        continue


    qc_true = y_test[
        mask
    ]


    qc_pred = test_pred[
        mask
    ]


    qc_accuracy = accuracy_score(
        qc_true,
        qc_pred,
    )


    qc_macro_f1 = f1_score(
        qc_true,
        qc_pred,
        average="macro",
        zero_division=0,
    )


    print(
        "Accuracy:",
        f"{qc_accuracy:.4f}"
    )


    print(
        "Macro F1:",
        f"{qc_macro_f1:.4f}"
    )


# =============================================================================
# SAVE MODEL
# =============================================================================

joblib.dump(
    {
        "model":
            best_model,

        "model_name":
            best_model_name,

        "features":
            FEATURE_COLUMNS,

        "class_order":
            CLASS_ORDER,

        "random_seed":
            RANDOM_SEED,
    },
    BEST_MODEL_PATH,
)


# =============================================================================
# SAVE REPORT
# =============================================================================

with open(
    REPORT_TXT,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "MRI DEMENTIA CLASSIFIER REPORT\n"
    )

    file.write(
        "=" * 80
        +
        "\n\n"
    )

    file.write(
        f"Dataset rows: "
        f"{len(working_df)}\n"
    )

    file.write(
        f"Train: "
        f"{len(train_df)}\n"
    )

    file.write(
        f"Validation: "
        f"{len(val_df)}\n"
    )

    file.write(
        f"Test: "
        f"{len(test_df)}\n\n"
    )

    file.write(
        "Validation comparison:\n"
    )

    file.write(
        comparison_df.to_string(
            index=False
        )
    )

    file.write(
        "\n\n"
    )

    file.write(
        f"Best model: "
        f"{best_model_name}\n\n"
    )

    file.write(
        f"Test accuracy: "
        f"{test_accuracy:.4f}\n"
    )

    file.write(
        f"Test macro F1: "
        f"{test_macro_f1:.4f}\n"
    )

    file.write(
        f"Test weighted F1: "
        f"{test_weighted_f1:.4f}\n\n"
    )

    file.write(
        "Classification report:\n"
    )

    file.write(
        report
    )

    file.write(
        "\n"
    )


# =============================================================================
# SAVE JSON SUMMARY
# =============================================================================

summary = {
    "dataset_rows":
        int(
            len(
                working_df
            )
        ),

    "train_rows":
        int(
            len(
                train_df
            )
        ),

    "validation_rows":
        int(
            len(
                val_df
            )
        ),

    "test_rows":
        int(
            len(
                test_df
            )
        ),

    "best_model":
        best_model_name,

    "test_accuracy":
        float(
            test_accuracy
        ),

    "test_macro_f1":
        float(
            test_macro_f1
        ),

    "test_weighted_f1":
        float(
            test_weighted_f1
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
# FINAL SUMMARY
# =============================================================================

heading(
    "MRI CLASSIFIER TRAINING COMPLETE"
)


print(
    "Best model:",
    best_model_name
)


print(
    "Test accuracy:",
    f"{test_accuracy:.4f}"
)


print(
    "Test macro F1:",
    f"{test_macro_f1:.4f}"
)


print(
    "Test weighted F1:",
    f"{test_weighted_f1:.4f}"
)


print()


print(
    "Model saved:"
)

print(
    BEST_MODEL_PATH
)


print()


print(
    "Comparison:"
)

print(
    METRICS_CSV
)


print()


print(
    "Test predictions:"
)

print(
    prediction_path
)


print()


print(
    "Confusion matrix:"
)

print(
    confusion_path
)


print()


print(
    "MRI dementia classifier baseline complete!"
)