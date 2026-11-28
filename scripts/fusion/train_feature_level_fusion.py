"""
train_feature_level_fusion.py

NEUROGUARD AI - FEATURE LEVEL MULTIMODAL FUSION
================================================

Combines:
1. MRI hippocampal engineered features
2. Clinical/tabular features

MRI features:
    LEFT_ANTERIOR_VOLUME
    LEFT_POSTERIOR_VOLUME
    LEFT_TOTAL_VOLUME
    RIGHT_ANTERIOR_VOLUME
    RIGHT_POSTERIOR_VOLUME
    RIGHT_TOTAL_VOLUME
    BILATERAL_HIPPOCAMPUS_VOLUME
    HIPPOCAMPUS_ASYMMETRY

Clinical features:
    MMSCORE
    CDGLOBAL
    CDRSB
    PTEDUCAT

    GENOTYPE
    PTGENDER
    PTRACCAT
    PTETHCAT
    PTMARRY

    FHQMOMAD
    FHQDADAD
    FHQSIB

    MH4CARD
    MH9ENDO
    MH2NEURL
    MH3HEAD
    MHPSYCH

Protocol:
    TRAIN       = 268
    VALIDATION  = 58
    TEST        = 58

1. Hyperparameter tuning uses TRAIN only with 5-fold CV.
2. Model selection uses VALIDATION macro-F1.
3. Winner is refitted on TRAIN + VALIDATION.
4. TEST is evaluated once.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
)
from sklearn.impute import SimpleImputer

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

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
# CONFIG
# =============================================================================

RANDOM_SEED = 42
CV_FOLDS = 5
PRIMARY_METRIC = "f1_macro"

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
    / "feature_level_fusion"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

VALIDATION_RESULTS_CSV = (
    OUTPUT_DIR
    / "validation_leaderboard.csv"
)

CV_RESULTS_CSV = (
    OUTPUT_DIR
    / "cv_results.csv"
)

FINAL_MODEL_PATH = (
    OUTPUT_DIR
    / "final_feature_level_fusion.joblib"
)

TEST_PREDICTIONS_CSV = (
    OUTPUT_DIR
    / "test_predictions.csv"
)

CONFUSION_MATRIX_PATH = (
    OUTPUT_DIR
    / "test_confusion_matrix.png"
)

REPORT_TXT = (
    OUTPUT_DIR
    / "feature_level_fusion_report.txt"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "feature_level_fusion_summary.json"
)


# =============================================================================
# FEATURES
# =============================================================================

MRI_NUMERIC = [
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


ALL_NUMERIC = (
    MRI_NUMERIC
    +
    CLINICAL_NUMERIC
)


ALL_FEATURES = (
    ALL_NUMERIC
    +
    CLINICAL_CATEGORICAL
)


# =============================================================================
# REFERENCE RESULTS
# =============================================================================

MRI_REFERENCE = {
    "accuracy": 0.5345,
    "macro_f1": 0.4771,
}


CLINICAL_REFERENCE = {
    "accuracy": 0.9483,
    "macro_f1": 0.9436,
}


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 110)
    print(text)
    print("=" * 110)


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
    result,
):

    print(
        "Accuracy:",
        f"{result['accuracy']:.4f}",
    )

    print(
        "Balanced accuracy:",
        f"{result['balanced_accuracy']:.4f}",
    )

    print(
        "Macro F1:",
        f"{result['macro_f1']:.4f}",
    )

    print(
        "Weighted F1:",
        f"{result['weighted_f1']:.4f}",
    )

    print(
        "Macro precision:",
        f"{result['macro_precision']:.4f}",
    )

    print(
        "Macro recall:",
        f"{result['macro_recall']:.4f}",
    )


# =============================================================================
# PREPROCESSOR
# =============================================================================

def make_preprocessor():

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


    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                ALL_NUMERIC,
            ),

            (
                "categorical",
                categorical_pipeline,
                CLINICAL_CATEGORICAL,
            ),
        ],
        remainder="drop",
    )


# =============================================================================
# MODEL CONFIGS
# =============================================================================

def build_model_configs():

    preprocessor = make_preprocessor()


    return {

        "Logistic Regression": {

            "estimator":
                Pipeline(
                    [
                        (
                            "preprocess",
                            preprocessor,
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


        "RBF SVM": {

            "estimator":
                Pipeline(
                    [
                        (
                            "preprocess",
                            preprocessor,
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


        "Random Forest": {

            "estimator":
                Pipeline(
                    [
                        (
                            "preprocess",
                            preprocessor,
                        ),

                        (
                            "model",
                            RandomForestClassifier(
                                random_state=RANDOM_SEED,
                                class_weight="balanced",
                                n_jobs=-1,
                            ),
                        ),
                    ]
                ),

            "params": {

                "model__n_estimators": [
                    300,
                    600,
                ],

                "model__max_depth": [
                    None,
                    4,
                    6,
                    8,
                ],

                "model__min_samples_leaf": [
                    1,
                    2,
                    4,
                    6,
                ],

                "model__max_features": [
                    "sqrt",
                    0.5,
                    None,
                ],
            },
        },


        "Extra Trees": {

            "estimator":
                Pipeline(
                    [
                        (
                            "preprocess",
                            preprocessor,
                        ),

                        (
                            "model",
                            ExtraTreesClassifier(
                                random_state=RANDOM_SEED,
                                class_weight="balanced",
                                n_jobs=-1,
                            ),
                        ),
                    ]
                ),

            "params": {

                "model__n_estimators": [
                    300,
                    600,
                ],

                "model__max_depth": [
                    None,
                    4,
                    6,
                    8,
                ],

                "model__min_samples_leaf": [
                    1,
                    2,
                    4,
                    6,
                ],

                "model__max_features": [
                    "sqrt",
                    0.5,
                    None,
                ],
            },
        },


        "Gradient Boosting": {

            "estimator":
                Pipeline(
                    [
                        (
                            "preprocess",
                            preprocessor,
                        ),

                        (
                            "model",
                            GradientBoostingClassifier(
                                random_state=RANDOM_SEED,
                            ),
                        ),
                    ]
                ),

            "params": {

                "model__n_estimators": [
                    50,
                    100,
                    150,
                    250,
                ],

                "model__learning_rate": [
                    0.01,
                    0.03,
                    0.05,
                    0.1,
                ],

                "model__max_depth": [
                    1,
                    2,
                    3,
                ],

                "model__min_samples_leaf": [
                    2,
                    4,
                    8,
                ],

                "model__subsample": [
                    0.7,
                    0.9,
                    1.0,
                ],
            },
        },


        "HistGradientBoosting": {

            "estimator":
                Pipeline(
                    [
                        (
                            "preprocess",
                            preprocessor,
                        ),

                        (
                            "model",
                            HistGradientBoostingClassifier(
                                random_state=RANDOM_SEED,
                                early_stopping=True,
                            ),
                        ),
                    ]
                ),

            "params": {

                "model__learning_rate": [
                    0.03,
                    0.05,
                    0.1,
                ],

                "model__max_iter": [
                    100,
                    200,
                    300,
                ],

                "model__max_leaf_nodes": [
                    7,
                    15,
                    31,
                ],

                "model__min_samples_leaf": [
                    5,
                    10,
                    20,
                ],

                "model__l2_regularization": [
                    0.0,
                    0.1,
                    1.0,
                ],
            },
        },
    }


# =============================================================================
# LOAD DATA
# =============================================================================

heading(
    "LOADING MRI + CLINICAL DATA"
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
# CLEAN TYPES
# =============================================================================

for column in ALL_NUMERIC:

    source = (
        mri_df
        if column in MRI_NUMERIC
        else clinical_df
    )

    source[
        column
    ] = pd.to_numeric(
        source[
            column
        ],
        errors="coerce",
    )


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


# =============================================================================
# BUILD MULTIMODAL TABLE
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
            MRI_NUMERIC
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
            CLINICAL_NUMERIC
            +
            CLINICAL_CATEGORICAL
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
        f"Expected 384 multimodal patients, "
        f"found {len(data_df)}."
    )


if data_df[
    "PTID"
].nunique() != 384:

    raise RuntimeError(
        "Duplicate multimodal PTIDs found."
    )


heading(
    "FEATURE-LEVEL FUSION DATASET"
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


print(
    "MRI features:",
    len(
        MRI_NUMERIC
    )
)


print(
    "Clinical raw features:",
    (
        len(
            CLINICAL_NUMERIC
        )
        +
        len(
            CLINICAL_CATEGORICAL
        )
    )
)


print(
    "Total raw multimodal features:",
    len(
        ALL_FEATURES
    )
)


# =============================================================================
# SPLIT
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
# CROSS VALIDATION
# =============================================================================

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_SEED,
)


# =============================================================================
# TRAIN CANDIDATES
# =============================================================================

heading(
    "TRAINING FEATURE-LEVEL MULTIMODAL MODELS"
)


model_configs = build_model_configs()


X_train = train_df[
    ALL_FEATURES
]


y_train = train_df[
    "DIAGNOSIS"
]


X_val = val_df[
    ALL_FEATURES
]


y_val = val_df[
    "DIAGNOSIS"
]


validation_rows = []

cv_rows = []

best_estimators = {}


for model_name, config in model_configs.items():

    print()
    print(
        "-" * 110
    )

    print(
        model_name
    )

    print(
        "-" * 110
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

        return_train_score=True,

        verbose=0,
    )


    grid.fit(
        X_train,
        y_train,
    )


    best_model = grid.best_estimator_


    best_estimators[
        model_name
    ] = best_model


    val_pred = best_model.predict(
        X_val
    )


    val_metrics = calculate_metrics(
        y_val,
        val_pred,
    )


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


    print()


    print(
        "Validation:"
    )


    print_metrics(
        val_metrics
    )


    validation_rows.append(
        {

            "MODEL":
                model_name,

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

            "BEST_PARAMS":
                json.dumps(
                    grid.best_params_
                ),
        }
    )


    best_index = grid.best_index_


    cv_rows.append(
        {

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

            "GENERALIZATION_GAP":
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
# SAVE CV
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
    "FEATURE-LEVEL FUSION VALIDATION LEADERBOARD"
)


print(
    validation_df[
        [
            "MODEL",
            "BEST_CV_MACRO_F1",
            "VAL_ACCURACY",
            "VAL_BALANCED_ACCURACY",
            "VAL_MACRO_F1",
            "VAL_WEIGHTED_F1",
        ]
    ].to_string(
        index=False
    )
)


# =============================================================================
# SELECT WINNER
# =============================================================================

winner = validation_df.iloc[
    0
]


winner_model_name = winner[
    "MODEL"
]


heading(
    "SELECTED FEATURE-LEVEL FUSION MODEL"
)


print(
    "Model:",
    winner_model_name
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
# REFIT ON TRAIN + VALIDATION
# =============================================================================

heading(
    "REFITTING FINAL FEATURE-LEVEL FUSION MODEL"
)


train_val_df = pd.concat(
    [
        train_df,
        val_df,
    ],
    ignore_index=True,
)


final_model = clone(
    best_estimators[
        winner_model_name
    ]
)


X_train_val = train_val_df[
    ALL_FEATURES
]


y_train_val = train_val_df[
    "DIAGNOSIS"
]


final_model.fit(
    X_train_val,
    y_train_val,
)


print(
    "Final training patients:",
    len(
        train_val_df
    )
)


# =============================================================================
# TEST
# =============================================================================

heading(
    "FINAL HELD-OUT TEST EVALUATION"
)


X_test = test_df[
    ALL_FEATURES
]


y_test = test_df[
    "DIAGNOSIS"
]


test_pred = final_model.predict(
    X_test
)


test_metrics = calculate_metrics(
    y_test,
    test_pred,
)


print(
    "Model:",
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


heading(
    "FEATURE-LEVEL FUSION CONFUSION MATRIX"
)


print(
    matrix
)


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
    "MRI + Clinical Feature-Level Fusion"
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
# SAVE TEST PREDICTIONS
# =============================================================================

prediction_df = test_df[
    [
        "PTID",
        "DIAGNOSIS",
        "VISIT_SELECTION",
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
        "DIAGNOSIS"
    ]
    ==
    prediction_df[
        "PREDICTED_DIAGNOSIS"
    ]
)


if hasattr(
    final_model,
    "predict_proba",
):

    probabilities = final_model.predict_proba(
        X_test
    )


    final_classes = list(
        final_model.classes_
    )


    for label in CLASS_ORDER:

        class_index = final_classes.index(
            label
        )


        prediction_df[
            f"P_{label}"
        ] = probabilities[
            :,
            class_index
        ]


prediction_df.to_csv(
    TEST_PREDICTIONS_CSV,
    index=False,
)


# =============================================================================
# COMPARISON
# =============================================================================

heading(
    "FINAL MULTIMODAL COMPARISON"
)


comparison = pd.DataFrame(
    [
        {
            "MODEL":
                "MRI",

            "TEST_ACCURACY":
                MRI_REFERENCE[
                    "accuracy"
                ],

            "TEST_MACRO_F1":
                MRI_REFERENCE[
                    "macro_f1"
                ],
        },

        {
            "MODEL":
                "Clinical",

            "TEST_ACCURACY":
                CLINICAL_REFERENCE[
                    "accuracy"
                ],

            "TEST_MACRO_F1":
                CLINICAL_REFERENCE[
                    "macro_f1"
                ],
        },

        {
            "MODEL":
                "Late Fusion",

            "TEST_ACCURACY":
                0.9483,

            "TEST_MACRO_F1":
                0.9436,
        },

        {
            "MODEL":
                f"Feature Fusion - {winner_model_name}",

            "TEST_ACCURACY":
                test_metrics[
                    "accuracy"
                ],

            "TEST_MACRO_F1":
                test_metrics[
                    "macro_f1"
                ],
        },
    ]
)


comparison = comparison.sort_values(
    by="TEST_MACRO_F1",
    ascending=False,
).reset_index(
    drop=True
)


print(
    comparison.to_string(
        index=False
    )
)


# =============================================================================
# DECISION
# =============================================================================

heading(
    "MULTIMODAL FINALIZATION DECISION"
)


clinical_macro_f1 = CLINICAL_REFERENCE[
    "macro_f1"
]


fusion_macro_f1 = test_metrics[
    "macro_f1"
]


difference = (
    fusion_macro_f1
    -
    clinical_macro_f1
)


print(
    "Clinical macro F1:",
    f"{clinical_macro_f1:.4f}"
)


print(
    "Feature fusion macro F1:",
    f"{fusion_macro_f1:.4f}"
)


print(
    "Difference:",
    f"{difference:+.4f}"
)


print()


if fusion_macro_f1 > clinical_macro_f1:

    final_decision = (
        "FEATURE_LEVEL_FUSION"
    )

    print(
        "Feature-level fusion improves over clinical-only."
    )

    print(
        "Select feature-level fusion as the final multimodal classifier."
    )


elif abs(
    difference
) < 1e-6:

    final_decision = (
        "CLINICAL_EQUIVALENT"
    )

    print(
        "Feature-level fusion equals the clinical model."
    )

    print(
        "MRI adds no measurable test improvement."
    )


else:

    final_decision = (
        "CLINICAL_DOMINANT"
    )

    print(
        "Feature-level fusion does not improve over clinical-only."
    )

    print(
        "Clinical information remains dominant."
    )


# =============================================================================
# SAVE MODEL
# =============================================================================

joblib.dump(
    {

        "model":
            final_model,

        "model_name":
            winner_model_name,

        "mri_features":
            MRI_NUMERIC,

        "clinical_numeric_features":
            CLINICAL_NUMERIC,

        "clinical_categorical_features":
            CLINICAL_CATEGORICAL,

        "all_features":
            ALL_FEATURES,

        "class_order":
            CLASS_ORDER,

        "random_seed":
            RANDOM_SEED,

        "test_metrics":
            test_metrics,

        "final_decision":
            final_decision,
    },

    FINAL_MODEL_PATH,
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
        "NEUROGUARD AI - FEATURE LEVEL MULTIMODAL FUSION\n"
    )

    file.write(
        "=" * 90
        +
        "\n\n"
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
        f"Selected model: "
        f"{winner_model_name}\n"
    )


    file.write(
        f"Validation macro F1: "
        f"{winner['VAL_MACRO_F1']:.4f}\n\n"
    )


    file.write(
        f"Test accuracy: "
        f"{test_metrics['accuracy']:.4f}\n"
    )


    file.write(
        f"Test balanced accuracy: "
        f"{test_metrics['balanced_accuracy']:.4f}\n"
    )


    file.write(
        f"Test macro F1: "
        f"{test_metrics['macro_f1']:.4f}\n"
    )


    file.write(
        f"Test weighted F1: "
        f"{test_metrics['weighted_f1']:.4f}\n\n"
    )


    file.write(
        test_report
    )


    file.write(
        "\n\nFinal decision:\n"
    )


    file.write(
        final_decision
    )


# =============================================================================
# SUMMARY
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

    "mri_feature_count":
        int(
            len(
                MRI_NUMERIC
            )
        ),

    "clinical_raw_feature_count":
        int(
            len(
                CLINICAL_NUMERIC
                +
                CLINICAL_CATEGORICAL
            )
        ),

    "total_raw_feature_count":
        int(
            len(
                ALL_FEATURES
            )
        ),

    "selected_model":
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

    "clinical_reference_macro_f1":
        clinical_macro_f1,

    "macro_f1_difference_vs_clinical":
        float(
            difference
        ),

    "final_decision":
        final_decision,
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
# FINAL
# =============================================================================

heading(
    "FEATURE-LEVEL FUSION COMPLETE"
)


print(
    "Selected model:",
    winner_model_name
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


print(
    "Test weighted F1:",
    f"{test_metrics['weighted_f1']:.4f}"
)


print()


print(
    "Final multimodal decision:",
    final_decision
)


print()


print(
    "Model:"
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
    "Feature-level MRI + Clinical fusion experiment complete!"
)