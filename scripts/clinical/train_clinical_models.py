"""
train_clinical_models.py

NEUROGUARD AI - CLINICAL/TABULAR MODEL TRAINING
================================================

Input:
    data/processed/clinical_model/clinical_aligned_384.csv

Frozen split:
    TRAIN       268
    VALIDATION   58
    TEST         58

Two feature sets
----------------
A) FULL CLINICAL
   - MMSCORE
   - CDGLOBAL
   - CDRSB
   - GENOTYPE
   - demographics
   - family history
   - medical history

B) NON-COGNITIVE
   - GENOTYPE
   - demographics
   - family history
   - medical history

FAQTOTAL / ADAS are excluded because they are entirely missing
at the MRI-aligned visits.

Models
------
- Logistic Regression
- RBF SVM
- Random Forest
- Extra Trees
- Gradient Boosting
- HistGradientBoosting

Methodology
-----------
1. Keep frozen TRAIN / VALIDATION / TEST split.
2. Fit preprocessing only on TRAIN.
3. Tune using 5-fold CV on TRAIN.
4. Compare candidates using VALIDATION macro-F1.
5. Evaluate TEST only after selecting the final configuration.
6. Macro-F1 is the primary metric.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone

from sklearn.compose import (
    ColumnTransformer,
)

from sklearn.pipeline import (
    Pipeline,
)

from sklearn.impute import (
    SimpleImputer,
)

from sklearn.preprocessing import (
    OneHotEncoder,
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clinical_model"
    / "clinical_aligned_384.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clinical_model"
    / "training"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

VALIDATION_RESULTS_CSV = (
    OUTPUT_DIR
    / "clinical_validation_leaderboard.csv"
)

CV_RESULTS_CSV = (
    OUTPUT_DIR
    / "clinical_cv_results.csv"
)

FINAL_MODEL_PATH = (
    OUTPUT_DIR
    / "final_clinical_classifier.joblib"
)

FINAL_TEST_PREDICTIONS_CSV = (
    OUTPUT_DIR
    / "clinical_test_predictions.csv"
)

CONFUSION_MATRIX_PATH = (
    OUTPUT_DIR
    / "clinical_test_confusion_matrix.png"
)

REPORT_TXT = (
    OUTPUT_DIR
    / "clinical_model_report.txt"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "clinical_model_summary.json"
)


# =============================================================================
# TARGET
# =============================================================================

TARGET_COLUMN = "DIAGNOSIS"

CLASS_ORDER = [
    "CN",
    "MCI",
    "AD",
]


# =============================================================================
# FEATURE SETS
# =============================================================================

COGNITIVE_NUMERIC = [
    "MMSCORE",
    "CDGLOBAL",
    "CDRSB",
]


OTHER_NUMERIC = [
    "PTEDUCAT",
]


CATEGORICAL = [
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


FULL_NUMERIC = (
    COGNITIVE_NUMERIC
    +
    OTHER_NUMERIC
)


NON_COGNITIVE_NUMERIC = (
    OTHER_NUMERIC
)


FEATURE_SETS = {

    "FULL_CLINICAL": {
        "numeric":
            FULL_NUMERIC,

        "categorical":
            CATEGORICAL,
    },

    "NON_COGNITIVE": {
        "numeric":
            NON_COGNITIVE_NUMERIC,

        "categorical":
            CATEGORICAL,
    },
}


# =============================================================================
# MRI REFERENCE
# =============================================================================

MRI_REFERENCE = {
    "accuracy": 0.5345,
    "macro_f1": 0.4771,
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


def make_preprocessor(
    numeric_columns,
    categorical_columns,
):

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
                numeric_columns,
            ),

            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ),
        ],
        remainder="drop",
    )


# =============================================================================
# LOAD DATA
# =============================================================================

heading(
    "LOADING ALIGNED CLINICAL DATASET"
)


if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"Aligned clinical dataset missing:\n"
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
    "Diagnosis:"
)


print(
    df[
        TARGET_COLUMN
    ].value_counts()
)


print()


print(
    "Split:"
)


print(
    df[
        "SPLIT"
    ].value_counts()
)


# =============================================================================
# VALIDATE DATASET
# =============================================================================

if len(
    df
) != 384:

    raise RuntimeError(
        f"Expected 384 patients, "
        f"found {len(df)}."
    )


if df[
    "PTID"
].nunique() != 384:

    raise RuntimeError(
        "Duplicate PTIDs found."
    )


all_required = {
    TARGET_COLUMN,
    "PTID",
    "SPLIT",
}

for feature_set in FEATURE_SETS.values():

    all_required.update(
        feature_set[
            "numeric"
        ]
    )

    all_required.update(
        feature_set[
            "categorical"
        ]
    )


missing_columns = [
    column
    for column
    in sorted(
        all_required
    )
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
# NORMALIZE CATEGORICAL VALUES
# =============================================================================

for column in CATEGORICAL:

    df[
        column
    ] = (
        df[
            column
        ]
        .astype("string")
        .str.strip()
    )


# =============================================================================
# NUMERIC CONVERSION
# =============================================================================

for column in set(
    FULL_NUMERIC
    +
    NON_COGNITIVE_NUMERIC
):

    df[
        column
    ] = pd.to_numeric(
        df[
            column
        ],
        errors="coerce",
    )


# =============================================================================
# SPLITS
# =============================================================================

train_df = df[
    df[
        "SPLIT"
    ]
    ==
    "TRAIN"
].copy()


val_df = df[
    df[
        "SPLIT"
    ]
    ==
    "VALIDATION"
].copy()


test_df = df[
    df[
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


# =============================================================================
# CROSS VALIDATION
# =============================================================================

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_SEED,
)


# =============================================================================
# MODEL CONFIGURATIONS
# =============================================================================

def build_model_configs(
    preprocessor,
):

    return {

        "Logistic Regression": {

            "estimator":
                Pipeline(
                    steps=[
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
                    steps=[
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
                    steps=[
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
                    steps=[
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
                    steps=[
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
                    steps=[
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
# TRAIN BOTH FEATURE SETS
# =============================================================================

heading(
    "TRAINING CLINICAL MODELS"
)


validation_rows = []

cv_rows = []

best_estimators = {}


for feature_set_name, feature_config in FEATURE_SETS.items():

    heading(
        f"{feature_set_name} FEATURE SET"
    )


    numeric_columns = feature_config[
        "numeric"
    ]


    categorical_columns = feature_config[
        "categorical"
    ]


    input_columns = (
        numeric_columns
        +
        categorical_columns
    )


    print(
        "Numeric features:",
        numeric_columns
    )


    print(
        "Categorical features:",
        categorical_columns
    )


    print(
        "Raw feature count:",
        len(
            input_columns
        )
    )


    preprocessor = make_preprocessor(
        numeric_columns,
        categorical_columns,
    )


    model_configs = build_model_configs(
        preprocessor
    )


    X_train = train_df[
        input_columns
    ]


    y_train = train_df[
        TARGET_COLUMN
    ]


    X_val = val_df[
        input_columns
    ]


    y_val = val_df[
        TARGET_COLUMN
    ]


    for model_name, config in model_configs.items():

        print()
        print(
            "-" * 105
        )

        print(
            feature_set_name,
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

            return_train_score=True,

            verbose=0,
        )


        grid.fit(
            X_train,
            y_train,
        )


        best_model = grid.best_estimator_


        best_estimators[
            (
                feature_set_name,
                model_name,
            )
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

                "FEATURE_SET":
                    feature_set_name,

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

                "FEATURE_SET":
                    feature_set_name,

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
    "VALIDATION LEADERBOARD"
)


print(
    validation_df[
        [
            "FEATURE_SET",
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


winner_feature_set = winner[
    "FEATURE_SET"
]


winner_model_name = winner[
    "MODEL"
]


heading(
    "SELECTED CLINICAL MODEL"
)


print(
    "Feature set:",
    winner_feature_set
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
# REFIT WINNER ON TRAIN + VALIDATION
# =============================================================================

heading(
    "REFITTING FINAL CLINICAL MODEL"
)


final_train_df = pd.concat(
    [
        train_df,
        val_df,
    ],
    ignore_index=True,
)


winner_config = FEATURE_SETS[
    winner_feature_set
]


winner_columns = (
    winner_config[
        "numeric"
    ]
    +
    winner_config[
        "categorical"
    ]
)


final_model = clone(
    best_estimators[
        (
            winner_feature_set,
            winner_model_name,
        )
    ]
)


X_final_train = final_train_df[
    winner_columns
]


y_final_train = final_train_df[
    TARGET_COLUMN
]


final_model.fit(
    X_final_train,
    y_final_train,
)


print(
    "Final training patients:",
    len(
        final_train_df
    )
)


print(
    final_train_df[
        TARGET_COLUMN
    ].value_counts()
)


# =============================================================================
# FINAL TEST
# =============================================================================

heading(
    "FINAL HELD-OUT TEST EVALUATION"
)


X_test = test_df[
    winner_columns
]


y_test = test_df[
    TARGET_COLUMN
]


test_pred = final_model.predict(
    X_test
)


test_metrics = calculate_metrics(
    y_test,
    test_pred,
)


print(
    "Feature set:",
    winner_feature_set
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
    "CONFUSION MATRIX"
)


print(
    matrix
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
    "Final Clinical Classifier\n"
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
# TEST PREDICTIONS
# =============================================================================

prediction_df = test_df[
    [
        "PTID",
        TARGET_COLUMN,
        "VISCODE",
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
        TARGET_COLUMN
    ]
    ==
    prediction_df[
        "PREDICTED_DIAGNOSIS"
    ]
)


prediction_df.to_csv(
    FINAL_TEST_PREDICTIONS_CSV,
    index=False,
)


# =============================================================================
# EXACT VS FALLBACK PERFORMANCE
# =============================================================================

heading(
    "TEST PERFORMANCE BY VISIT ALIGNMENT"
)


for visit_type in [

    "EXACT_MRI_VISIT",
    "FALLBACK_OTHER",

]:

    subset = prediction_df[
        prediction_df[
            "VISIT_SELECTION"
        ]
        ==
        visit_type
    ]


    print()


    print(
        visit_type,
        "subjects:",
        len(
            subset
        )
    )


    if len(
        subset
    ) == 0:

        continue


    subset_metrics = calculate_metrics(

        subset[
            TARGET_COLUMN
        ],

        subset[
            "PREDICTED_DIAGNOSIS"
        ],
    )


    print_metrics(
        subset_metrics
    )


# =============================================================================
# CLINICAL MODEL COMPARISON
# =============================================================================

heading(
    "CLINICAL MODEL COMPARISON"
)


print(
    "Final MRI model"
)

print(
    "Accuracy:",
    f"{MRI_REFERENCE['accuracy']:.4f}"
)

print(
    "Macro F1:",
    f"{MRI_REFERENCE['macro_f1']:.4f}"
)


print()


print(
    "Final Clinical model"
)

print(
    "Feature set:",
    winner_feature_set
)

print(
    "Model:",
    winner_model_name
)

print(
    "Accuracy:",
    f"{test_metrics['accuracy']:.4f}"
)

print(
    "Macro F1:",
    f"{test_metrics['macro_f1']:.4f}"
)


print()


print(
    "Accuracy change vs MRI:",
    f"{test_metrics['accuracy'] - MRI_REFERENCE['accuracy']:+.4f}"
)


print(
    "Macro F1 change vs MRI:",
    f"{test_metrics['macro_f1'] - MRI_REFERENCE['macro_f1']:+.4f}"
)


# =============================================================================
# SAVE MODEL
# =============================================================================

joblib.dump(
    {

        "model":
            final_model,

        "feature_set":
            winner_feature_set,

        "model_name":
            winner_model_name,

        "numeric_features":
            winner_config[
                "numeric"
            ],

        "categorical_features":
            winner_config[
                "categorical"
            ],

        "all_features":
            winner_columns,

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
# REPORT
# =============================================================================

with open(
    REPORT_TXT,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "NEUROGUARD AI - FINAL CLINICAL MODEL REPORT\n"
    )

    file.write(
        "=" * 85
        +
        "\n\n"
    )

    file.write(
        f"Patients: "
        f"{len(df)}\n"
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
        f"Selected feature set: "
        f"{winner_feature_set}\n"
    )

    file.write(
        f"Selected model: "
        f"{winner_model_name}\n\n"
    )

    file.write(
        f"Validation macro F1: "
        f"{winner['VAL_MACRO_F1']:.4f}\n"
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
        "\n\n"
    )

    file.write(
        "MRI comparison\n"
    )

    file.write(
        "--------------\n"
    )

    file.write(
        f"MRI accuracy: "
        f"{MRI_REFERENCE['accuracy']:.4f}\n"
    )

    file.write(
        f"MRI macro F1: "
        f"{MRI_REFERENCE['macro_f1']:.4f}\n"
    )


# =============================================================================
# SUMMARY JSON
# =============================================================================

summary = {

    "patients":
        int(
            len(
                df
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

    "selected_feature_set":
        winner_feature_set,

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

    "mri_accuracy":
        MRI_REFERENCE[
            "accuracy"
        ],

    "mri_macro_f1":
        MRI_REFERENCE[
            "macro_f1"
        ],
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
    "CLINICAL TRAINING COMPLETE"
)


print(
    "Selected feature set:",
    winner_feature_set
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
    "Final model:"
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
    FINAL_TEST_PREDICTIONS_CSV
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
    "Clinical model training complete!"
)