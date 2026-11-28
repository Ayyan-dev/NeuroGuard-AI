"""
finalize_mri_qc_aware_models.py

FINAL MRI CLASSICAL MODEL OPTIMIZATION
======================================

Purpose
-------
Finalize the MRI dementia-classification branch before moving to
clinical/tabular modeling.

Dataset:
    384 unique ADNI patients

Fixed split:
    TRAIN      = 268
    VALIDATION = 58
    TEST       = 58

MRI features:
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

Experiments:
    A. Train on ALL training patients
    B. Train on PASS-QC training patients only

For each training strategy, tune:
    - Logistic Regression
    - RBF SVM
    - Random Forest
    - Extra Trees
    - Gradient Boosting
    - HistGradientBoosting

IMPORTANT METHODOLOGY
---------------------
1. TEST SET IS NOT USED FOR HYPERPARAMETER TUNING.
2. Hyperparameters are tuned using cross-validation on TRAIN only.
3. Model/strategy selection is based on VALIDATION macro-F1.
4. TEST is evaluated only after the final configuration is selected.
5. Macro-F1 is the primary metric because CN/MCI/AD are imbalanced.

Current models to beat:
    Gradient Boosting baseline:
        Test Accuracy  = 0.5345
        Test Macro F1  = 0.4771

    ROI 3D CNN:
        Test Accuracy  = 0.5690
        Test Macro F1  = 0.4348

    Hybrid MRI:
        Test Accuracy  = 0.4483
        Test Macro F1  = 0.2917
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
)

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
)

from sklearn.linear_model import (
    LogisticRegression,
)

from sklearn.svm import (
    SVC,
)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)


warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_SEED = 42

CV_FOLDS = 5

PRIMARY_METRIC = "f1_macro"


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


FEATURES_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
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
    / "mri_finalization"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


CV_RESULTS_CSV = (
    OUTPUT_DIR
    / "cross_validation_results.csv"
)


VALIDATION_RESULTS_CSV = (
    OUTPUT_DIR
    / "validation_model_comparison.csv"
)


FINAL_MODEL_PATH = (
    OUTPUT_DIR
    / "final_mri_classifier.joblib"
)


FINAL_TEST_PREDICTIONS_CSV = (
    OUTPUT_DIR
    / "final_test_predictions.csv"
)


FINAL_REPORT_TXT = (
    OUTPUT_DIR
    / "final_mri_classifier_report.txt"
)


FINAL_SUMMARY_JSON = (
    OUTPUT_DIR
    / "final_mri_classifier_summary.json"
)


CONFUSION_MATRIX_PATH = (
    OUTPUT_DIR
    / "final_test_confusion_matrix.png"
)


# =============================================================================
# FEATURES / LABELS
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
# EXISTING MRI RESULTS
# =============================================================================

REFERENCE_RESULTS = {

    "Gradient Boosting Baseline": {
        "accuracy": 0.5345,
        "macro_f1": 0.4771,
    },

    "ROI 3D CNN": {
        "accuracy": 0.5690,
        "macro_f1": 0.4348,
    },

    "Hybrid MRI Fusion": {
        "accuracy": 0.4483,
        "macro_f1": 0.2917,
    },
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

        "macro_precision":
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),

        "macro_recall":
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            ),
    }


def print_metrics(
    metrics,
):

    print(
        "Accuracy:",
        f"{metrics['accuracy']:.4f}",
    )

    print(
        "Balanced accuracy:",
        f"{metrics['balanced_accuracy']:.4f}",
    )

    print(
        "Macro F1:",
        f"{metrics['macro_f1']:.4f}",
    )

    print(
        "Weighted F1:",
        f"{metrics['weighted_f1']:.4f}",
    )

    print(
        "Macro precision:",
        f"{metrics['macro_precision']:.4f}",
    )

    print(
        "Macro recall:",
        f"{metrics['macro_recall']:.4f}",
    )


# =============================================================================
# LOAD DATA
# =============================================================================

heading(
    "LOADING MRI FEATURE DATA"
)


if not FEATURES_CSV.exists():

    raise FileNotFoundError(
        f"Feature file not found:\n"
        f"{FEATURES_CSV}"
    )


if not SPLIT_CSV.exists():

    raise FileNotFoundError(
        f"Split file not found:\n"
        f"{SPLIT_CSV}"
    )


features_df = pd.read_csv(
    FEATURES_CSV
)


split_df = pd.read_csv(
    SPLIT_CSV
)


print(
    "Feature rows:",
    len(
        features_df
    )
)


print(
    "Unique feature PTIDs:",
    features_df[
        "PTID"
    ].nunique()
)


print(
    "Split rows:",
    len(
        split_df
    )
)


# =============================================================================
# VALIDATE COLUMNS
# =============================================================================

required_columns = (
    [
        "PTID",
        TARGET_COLUMN,
        "LEFT_QC",
        "RIGHT_QC",
        "SUBJECT_QC",
    ]
    +
    FEATURE_COLUMNS
)


missing = [
    column
    for column
    in required_columns
    if column not in features_df.columns
]


if missing:

    raise RuntimeError(
        "Missing feature columns:\n"
        +
        "\n".join(
            missing
        )
    )


# =============================================================================
# MERGE FROZEN SPLIT
# =============================================================================

data_df = features_df.merge(
    split_df[
        [
            "PTID",
            "SPLIT",
        ]
    ],
    on="PTID",
    how="inner",
    validate="one_to_one",
)


if len(
    data_df
) != 384:

    raise RuntimeError(
        f"Expected 384 merged patients, "
        f"found {len(data_df)}."
    )


if data_df[
    "PTID"
].nunique() != 384:

    raise RuntimeError(
        "Patient duplication detected."
    )


# =============================================================================
# NUMERIC VALIDATION
# =============================================================================

for column in FEATURE_COLUMNS:

    data_df[
        column
    ] = pd.to_numeric(
        data_df[
            column
        ],
        errors="coerce",
    )


invalid_rows = data_df[
    FEATURE_COLUMNS
].isna().any(
    axis=1
)


if invalid_rows.any():

    raise RuntimeError(
        f"{invalid_rows.sum()} patients "
        f"contain missing MRI features."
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
    "FROZEN PATIENT SPLIT"
)


for name, subset in [

    (
        "TRAIN",
        train_df,
    ),

    (
        "VALIDATION",
        val_df,
    ),

    (
        "TEST",
        test_df,
    ),
]:

    print()
    print(
        name,
        ":",
        len(
            subset
        ),
    )

    print(
        subset[
            TARGET_COLUMN
        ].value_counts()
    )

    print(
        "QC:"
    )

    print(
        subset[
            "SUBJECT_QC"
        ].value_counts()
    )


# =============================================================================
# PASS SUBSETS
# =============================================================================

train_pass_df = train_df[
    train_df[
        "SUBJECT_QC"
    ]
    ==
    "PASS"
].copy()


val_pass_df = val_df[
    val_df[
        "SUBJECT_QC"
    ]
    ==
    "PASS"
].copy()


test_pass_df = test_df[
    test_df[
        "SUBJECT_QC"
    ]
    ==
    "PASS"
].copy()


heading(
    "PASS-QC SUBSETS"
)


print(
    "PASS train:",
    len(
        train_pass_df
    )
)


print(
    train_pass_df[
        TARGET_COLUMN
    ].value_counts()
)


print()


print(
    "PASS validation:",
    len(
        val_pass_df
    )
)


print(
    val_pass_df[
        TARGET_COLUMN
    ].value_counts()
)


print()


print(
    "PASS test:",
    len(
        test_pass_df
    )
)


print(
    test_pass_df[
        TARGET_COLUMN
    ].value_counts()
)


# =============================================================================
# CROSS VALIDATION
# =============================================================================

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_SEED,
)


# =============================================================================
# MODEL DEFINITIONS
# =============================================================================

model_configs = {

    # =========================================================================
    # LOGISTIC REGRESSION
    # =========================================================================

    "Logistic Regression": {

        "estimator":
            Pipeline(
                [
                    (
                        "scaler",
                        StandardScaler(),
                    ),

                    (
                        "model",
                        LogisticRegression(
                            max_iter=5000,
                            class_weight="balanced",
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),

        "params": {

            "model__C": [
                0.01,
                0.05,
                0.1,
                0.5,
                1.0,
                2.0,
                5.0,
                10.0,
            ],
        },
    },


    # =========================================================================
    # RBF SVM
    # =========================================================================

    "RBF SVM": {

        "estimator":
            Pipeline(
                [
                    (
                        "scaler",
                        StandardScaler(),
                    ),

                    (
                        "model",
                        SVC(
                            kernel="rbf",
                            class_weight="balanced",
                            probability=True,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),

        "params": {

            "model__C": [
                0.1,
                0.5,
                1.0,
                2.0,
                5.0,
                10.0,
            ],

            "model__gamma": [
                "scale",
                0.001,
                0.01,
                0.05,
                0.1,
            ],
        },
    },


    # =========================================================================
    # RANDOM FOREST
    # =========================================================================

    "Random Forest": {

        "estimator":
            RandomForestClassifier(
                random_state=RANDOM_SEED,
                class_weight="balanced",
                n_jobs=-1,
            ),

        "params": {

            "n_estimators": [
                300,
                600,
            ],

            "max_depth": [
                None,
                4,
                6,
                8,
            ],

            "min_samples_leaf": [
                1,
                2,
                4,
                6,
            ],

            "max_features": [
                "sqrt",
                0.5,
                None,
            ],
        },
    },


    # =========================================================================
    # EXTRA TREES
    # =========================================================================

    "Extra Trees": {

        "estimator":
            ExtraTreesClassifier(
                random_state=RANDOM_SEED,
                class_weight="balanced",
                n_jobs=-1,
            ),

        "params": {

            "n_estimators": [
                300,
                600,
            ],

            "max_depth": [
                None,
                4,
                6,
                8,
            ],

            "min_samples_leaf": [
                1,
                2,
                4,
                6,
            ],

            "max_features": [
                "sqrt",
                0.5,
                None,
            ],
        },
    },


    # =========================================================================
    # GRADIENT BOOSTING
    # =========================================================================

    "Gradient Boosting": {

        "estimator":
            GradientBoostingClassifier(
                random_state=RANDOM_SEED,
            ),

        "params": {

            "n_estimators": [
                50,
                100,
                150,
                250,
            ],

            "learning_rate": [
                0.01,
                0.03,
                0.05,
                0.1,
            ],

            "max_depth": [
                1,
                2,
                3,
            ],

            "min_samples_leaf": [
                2,
                4,
                8,
            ],

            "subsample": [
                0.7,
                0.9,
                1.0,
            ],
        },
    },


    # =========================================================================
    # HISTOGRAM GRADIENT BOOSTING
    # =========================================================================

    "HistGradientBoosting": {

        "estimator":
            HistGradientBoostingClassifier(
                random_state=RANDOM_SEED,
                early_stopping=True,
            ),

        "params": {

            "learning_rate": [
                0.03,
                0.05,
                0.1,
            ],

            "max_iter": [
                100,
                200,
                300,
            ],

            "max_leaf_nodes": [
                7,
                15,
                31,
            ],

            "min_samples_leaf": [
                5,
                10,
                20,
            ],

            "l2_regularization": [
                0.0,
                0.1,
                1.0,
            ],
        },
    },
}


# =============================================================================
# TRAINING STRATEGIES
# =============================================================================

training_strategies = {

    "ALL_QC": {
        "train_df":
            train_df,
    },

    "PASS_ONLY": {
        "train_df":
            train_pass_df,
    },
}


# =============================================================================
# TUNING
# =============================================================================

heading(
    "CROSS-VALIDATED MODEL TUNING"
)


validation_rows = []

cv_rows = []

best_estimators = {}


for strategy_name, strategy in training_strategies.items():

    strategy_train_df = strategy[
        "train_df"
    ]


    X_strategy_train = strategy_train_df[
        FEATURE_COLUMNS
    ].values


    y_strategy_train = strategy_train_df[
        TARGET_COLUMN
    ].values


    print()
    print(
        "#" * 105
    )

    print(
        "TRAINING STRATEGY:",
        strategy_name
    )

    print(
        "Training patients:",
        len(
            strategy_train_df
        )
    )

    print(
        "#" * 105
    )


    for model_name, config in model_configs.items():

        print()
        print(
            "-" * 105
        )

        print(
            strategy_name,
            "|",
            model_name
        )

        print(
            "-" * 105
        )


        grid = GridSearchCV(

            estimator=clone(
                config[
                    "estimator"
                ]
            ),

            param_grid=config[
                "params"
            ],

            scoring=PRIMARY_METRIC,

            cv=cv,

            n_jobs=-1,

            refit=True,

            verbose=0,

            return_train_score=True,
        )


        grid.fit(
            X_strategy_train,
            y_strategy_train,
        )


        best_model = grid.best_estimator_


        best_estimators[
            (
                strategy_name,
                model_name,
            )
        ] = best_model


        print(
            "Best CV macro F1:",
            f"{grid.best_score_:.4f}"
        )


        print(
            "Best parameters:"
        )

        print(
            grid.best_params_
        )


        # =====================================================================
        # VALIDATION — ALL PATIENTS
        # =====================================================================

        X_val = val_df[
            FEATURE_COLUMNS
        ].values


        y_val = val_df[
            TARGET_COLUMN
        ].values


        val_pred = best_model.predict(
            X_val
        )


        val_metrics = calculate_metrics(
            y_val,
            val_pred,
        )


        # =====================================================================
        # VALIDATION — PASS ONLY
        # =====================================================================

        X_val_pass = val_pass_df[
            FEATURE_COLUMNS
        ].values


        y_val_pass = val_pass_df[
            TARGET_COLUMN
        ].values


        val_pass_pred = best_model.predict(
            X_val_pass
        )


        val_pass_metrics = calculate_metrics(
            y_val_pass,
            val_pass_pred,
        )


        print()


        print(
            "Validation ALL:"
        )

        print_metrics(
            val_metrics
        )


        print()


        print(
            "Validation PASS only:"
        )

        print_metrics(
            val_pass_metrics
        )


        validation_rows.append(
            {

                "TRAINING_STRATEGY":
                    strategy_name,

                "MODEL":
                    model_name,

                "TRAIN_PATIENTS":
                    len(
                        strategy_train_df
                    ),

                "BEST_CV_MACRO_F1":
                    grid.best_score_,

                "VAL_ACCURACY":
                    val_metrics[
                        "accuracy"
                    ],

                "VAL_BALANCED_ACCURACY":
                    val_metrics[
                        "balanced_accuracy"
                    ],

                "VAL_MACRO_F1":
                    val_metrics[
                        "macro_f1"
                    ],

                "VAL_WEIGHTED_F1":
                    val_metrics[
                        "weighted_f1"
                    ],

                "VAL_MACRO_PRECISION":
                    val_metrics[
                        "macro_precision"
                    ],

                "VAL_MACRO_RECALL":
                    val_metrics[
                        "macro_recall"
                    ],

                "VAL_PASS_ACCURACY":
                    val_pass_metrics[
                        "accuracy"
                    ],

                "VAL_PASS_MACRO_F1":
                    val_pass_metrics[
                        "macro_f1"
                    ],

                "BEST_PARAMS":
                    json.dumps(
                        grid.best_params_
                    ),
            }
        )


        best_index = grid.best_index_


        cv_rows.append(
            {

                "TRAINING_STRATEGY":
                    strategy_name,

                "MODEL":
                    model_name,

                "BEST_CV_MACRO_F1":
                    grid.best_score_,

                "BEST_CV_TRAIN_MACRO_F1":
                    grid.cv_results_[
                        "mean_train_score"
                    ][
                        best_index
                    ],

                "CV_GENERALIZATION_GAP":
                    (
                        grid.cv_results_[
                            "mean_train_score"
                        ][
                            best_index
                        ]
                        -
                        grid.best_score_
                    ),

                "BEST_PARAMS":
                    json.dumps(
                        grid.best_params_
                    ),
            }
        )


# =============================================================================
# SAVE CV RESULTS
# =============================================================================

cv_df = pd.DataFrame(
    cv_rows
)


cv_df = cv_df.sort_values(
    by="BEST_CV_MACRO_F1",
    ascending=False,
).reset_index(
    drop=True
)


cv_df.to_csv(
    CV_RESULTS_CSV,
    index=False,
)


# =============================================================================
# VALIDATION LEADERBOARD
# =============================================================================

validation_df = pd.DataFrame(
    validation_rows
)


validation_df = validation_df.sort_values(
    by=[
        "VAL_MACRO_F1",
        "VAL_BALANCED_ACCURACY",
        "VAL_ACCURACY",
        "BEST_CV_MACRO_F1",
    ],
    ascending=False,
).reset_index(
    drop=True
)


validation_df.to_csv(
    VALIDATION_RESULTS_CSV,
    index=False,
)


heading(
    "FINAL VALIDATION LEADERBOARD"
)


print(
    validation_df[
        [
            "TRAINING_STRATEGY",
            "MODEL",
            "BEST_CV_MACRO_F1",
            "VAL_ACCURACY",
            "VAL_BALANCED_ACCURACY",
            "VAL_MACRO_F1",
            "VAL_PASS_MACRO_F1",
        ]
    ].to_string(
        index=False
    )
)


# =============================================================================
# SELECT FINAL CONFIGURATION
# =============================================================================

winner = validation_df.iloc[
    0
]


winner_strategy = winner[
    "TRAINING_STRATEGY"
]


winner_model_name = winner[
    "MODEL"
]


heading(
    "SELECTED FINAL MRI CONFIGURATION"
)


print(
    "Training strategy:",
    winner_strategy
)


print(
    "Model:",
    winner_model_name
)


print(
    "Validation macro F1:",
    f"{winner['VAL_MACRO_F1']:.4f}"
)


print(
    "Validation balanced accuracy:",
    f"{winner['VAL_BALANCED_ACCURACY']:.4f}"
)


print(
    "Validation accuracy:",
    f"{winner['VAL_ACCURACY']:.4f}"
)


print(
    "Best CV macro F1:",
    f"{winner['BEST_CV_MACRO_F1']:.4f}"
)


print(
    "Parameters:"
)

print(
    winner[
        "BEST_PARAMS"
    ]
)


# =============================================================================
# RETRAIN WINNER ON TRAIN + VALIDATION
# =============================================================================

heading(
    "REFITTING FINAL MRI MODEL"
)


if winner_strategy == "ALL_QC":

    final_training_df = pd.concat(
        [
            train_df,
            val_df,
        ],
        ignore_index=True,
    )


elif winner_strategy == "PASS_ONLY":

    final_training_df = pd.concat(
        [
            train_pass_df,
            val_pass_df,
        ],
        ignore_index=True,
    )


else:

    raise RuntimeError(
        f"Unknown strategy: "
        f"{winner_strategy}"
    )


print(
    "Final training patients:",
    len(
        final_training_df
    )
)


print(
    final_training_df[
        TARGET_COLUMN
    ].value_counts()
)


final_model = clone(
    best_estimators[
        (
            winner_strategy,
            winner_model_name,
        )
    ]
)


X_final_train = final_training_df[
    FEATURE_COLUMNS
].values


y_final_train = final_training_df[
    TARGET_COLUMN
].values


final_model.fit(
    X_final_train,
    y_final_train,
)


# =============================================================================
# FINAL TEST — ONLY NOW
# =============================================================================

heading(
    "FINAL HELD-OUT TEST EVALUATION"
)


X_test = test_df[
    FEATURE_COLUMNS
].values


y_test = test_df[
    TARGET_COLUMN
].values


test_pred = final_model.predict(
    X_test
)


test_metrics = calculate_metrics(
    y_test,
    test_pred,
)


print(
    "FINAL MODEL:"
)

print(
    winner_strategy,
    "|",
    winner_model_name
)


print()


print_metrics(
    test_metrics
)


print()


test_report = classification_report(
    y_test,
    test_pred,
    labels=CLASS_ORDER,
    target_names=CLASS_ORDER,
    digits=4,
    zero_division=0,
)


print(
    test_report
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


# =============================================================================
# PASS / REVIEW TEST PERFORMANCE
# =============================================================================

heading(
    "FINAL TEST PERFORMANCE BY MRI QC"
)


test_prediction_df = test_df[
    [
        "PTID",
        TARGET_COLUMN,
        "SUBJECT_QC",
    ]
].copy()


test_prediction_df[
    "PREDICTED_DIAGNOSIS"
] = test_pred


test_prediction_df[
    "CORRECT"
] = (
    test_prediction_df[
        TARGET_COLUMN
    ]
    ==
    test_prediction_df[
        "PREDICTED_DIAGNOSIS"
    ]
)


for qc_label in [
    "PASS",
    "REVIEW",
]:

    mask = (
        test_prediction_df[
            "SUBJECT_QC"
        ]
        ==
        qc_label
    )


    subset = test_prediction_df[
        mask
    ]


    print()


    print(
        qc_label,
        "subjects:",
        len(
            subset
        )
    )


    if len(
        subset
    ) == 0:

        continue


    qc_metrics = calculate_metrics(

        subset[
            TARGET_COLUMN
        ],

        subset[
            "PREDICTED_DIAGNOSIS"
        ],
    )


    print_metrics(
        qc_metrics
    )


# =============================================================================
# SAVE TEST PREDICTIONS
# =============================================================================

test_prediction_df.to_csv(
    FINAL_TEST_PREDICTIONS_CSV,
    index=False,
)


# =============================================================================
# SAVE CONFUSION MATRIX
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
    "Final MRI Classifier\n"
    "Held-Out Test Confusion Matrix"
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
# SAVE FINAL MODEL
# =============================================================================

joblib.dump(
    {

        "model":
            final_model,

        "model_name":
            winner_model_name,

        "training_strategy":
            winner_strategy,

        "features":
            FEATURE_COLUMNS,

        "class_order":
            CLASS_ORDER,

        "random_seed":
            RANDOM_SEED,

        "test_metrics":
            test_metrics,
    },

    FINAL_MODEL_PATH,
)


# =============================================================================
# COMPARE AGAINST ALL MRI EXPERIMENTS
# =============================================================================

heading(
    "FINAL MRI MODEL COMPARISON"
)


comparison_rows = []


for name, values in REFERENCE_RESULTS.items():

    comparison_rows.append(
        {
            "MODEL":
                name,

            "TEST_ACCURACY":
                values[
                    "accuracy"
                ],

            "TEST_MACRO_F1":
                values[
                    "macro_f1"
                ],
        }
    )


comparison_rows.append(
    {

        "MODEL":
            (
                f"Final QC-Aware "
                f"{winner_model_name} "
                f"({winner_strategy})"
            ),

        "TEST_ACCURACY":
            test_metrics[
                "accuracy"
            ],

        "TEST_MACRO_F1":
            test_metrics[
                "macro_f1"
            ],
    }
)


comparison_df = pd.DataFrame(
    comparison_rows
)


comparison_df = comparison_df.sort_values(
    by="TEST_MACRO_F1",
    ascending=False,
).reset_index(
    drop=True
)


print(
    comparison_df.to_string(
        index=False
    )
)


# =============================================================================
# FINAL DECISION
# =============================================================================

current_best_macro_f1 = (
    REFERENCE_RESULTS[
        "Gradient Boosting Baseline"
    ][
        "macro_f1"
    ]
)


new_macro_f1 = test_metrics[
    "macro_f1"
]


improvement = (
    new_macro_f1
    -
    current_best_macro_f1
)


heading(
    "MRI FINALIZATION DECISION"
)


print(
    "Previous best macro F1:",
    f"{current_best_macro_f1:.4f}"
)


print(
    "New finalization macro F1:",
    f"{new_macro_f1:.4f}"
)


print(
    "Change:",
    f"{improvement:+.4f}"
)


print()


if new_macro_f1 > current_best_macro_f1:

    selected_final_name = (
        f"{winner_model_name} "
        f"({winner_strategy})"
    )


    print(
        "NEW MODEL WINS."
    )


    print(
        "The QC-aware tuned model becomes "
        "the selected MRI classifier."
    )


else:

    selected_final_name = (
        "Gradient Boosting Baseline"
    )


    print(
        "ORIGINAL GRADIENT BOOSTING BASELINE REMAINS BETTER."
    )


    print(
        "The baseline remains the selected MRI classifier."
    )


# =============================================================================
# SAVE REPORT
# =============================================================================

with open(
    FINAL_REPORT_TXT,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "FINAL MRI CLASSIFIER OPTIMIZATION REPORT\n"
    )


    file.write(
        "=" * 90
        +
        "\n\n"
    )


    file.write(
        "Dataset\n"
    )


    file.write(
        "-------\n"
    )


    file.write(
        f"Patients: "
        f"{len(data_df)}\n"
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
        "Selected validation configuration\n"
    )


    file.write(
        "---------------------------------\n"
    )


    file.write(
        f"Strategy: "
        f"{winner_strategy}\n"
    )


    file.write(
        f"Model: "
        f"{winner_model_name}\n"
    )


    file.write(
        f"Validation macro F1: "
        f"{winner['VAL_MACRO_F1']:.4f}\n"
    )


    file.write(
        f"Validation balanced accuracy: "
        f"{winner['VAL_BALANCED_ACCURACY']:.4f}\n"
    )


    file.write(
        f"Best CV macro F1: "
        f"{winner['BEST_CV_MACRO_F1']:.4f}\n\n"
    )


    file.write(
        "Held-out test\n"
    )


    file.write(
        "-------------\n"
    )


    file.write(
        f"Accuracy: "
        f"{test_metrics['accuracy']:.4f}\n"
    )


    file.write(
        f"Balanced accuracy: "
        f"{test_metrics['balanced_accuracy']:.4f}\n"
    )


    file.write(
        f"Macro F1: "
        f"{test_metrics['macro_f1']:.4f}\n"
    )


    file.write(
        f"Weighted F1: "
        f"{test_metrics['weighted_f1']:.4f}\n\n"
    )


    file.write(
        test_report
    )


    file.write(
        "\n\n"
    )


    file.write(
        "MRI model comparison\n"
    )


    file.write(
        "--------------------\n"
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
        "FINAL SELECTED MRI MODEL:\n"
    )


    file.write(
        selected_final_name
    )


# =============================================================================
# SAVE SUMMARY
# =============================================================================

summary = {

    "patients":
        int(
            len(
                data_df
            )
        ),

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

    "selected_tuning_strategy":
        winner_strategy,

    "selected_tuned_model":
        winner_model_name,

    "validation_macro_f1":
        float(
            winner[
                "VAL_MACRO_F1"
            ]
        ),

    "test_accuracy":
        float(
            test_metrics[
                "accuracy"
            ]
        ),

    "test_balanced_accuracy":
        float(
            test_metrics[
                "balanced_accuracy"
            ]
        ),

    "test_macro_f1":
        float(
            test_metrics[
                "macro_f1"
            ]
        ),

    "test_weighted_f1":
        float(
            test_metrics[
                "weighted_f1"
            ]
        ),

    "previous_best_macro_f1":
        current_best_macro_f1,

    "macro_f1_change":
        float(
            improvement
        ),

    "final_selected_mri_model":
        selected_final_name,
}


with open(
    FINAL_SUMMARY_JSON,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=2,
    )


# =============================================================================
# FINAL
# =============================================================================

heading(
    "MRI QC-AWARE FINALIZATION COMPLETE"
)


print(
    "Tuned candidate:"
)


print(
    winner_model_name,
    "|",
    winner_strategy
)


print()


print(
    "Test accuracy:",
    f"{test_metrics['accuracy']:.4f}"
)


print(
    "Test balanced accuracy:",
    f"{test_metrics['balanced_accuracy']:.4f}"
)


print(
    "Test macro F1:",
    f"{test_metrics['macro_f1']:.4f}"
)


print()


print(
    "FINAL SELECTED MRI MODEL:"
)


print(
    selected_final_name
)


print()


print(
    "Tuned model saved:"
)

print(
    FINAL_MODEL_PATH
)


print()


print(
    "Validation leaderboard:"
)

print(
    VALIDATION_RESULTS_CSV
)


print()


print(
    "Final test predictions:"
)

print(
    FINAL_TEST_PREDICTIONS_CSV
)


print()


print(
    "Final confusion matrix:"
)

print(
    CONFUSION_MATRIX_PATH
)


print()


print(
    "MRI QC-aware optimization complete!"
)