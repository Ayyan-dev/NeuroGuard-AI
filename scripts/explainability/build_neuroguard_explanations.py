"""
build_neuroguard_explanations.py

NEUROGUARD AI - EXPLAINABILITY LAYER
====================================

Purpose
-------
Create explainability outputs for the frozen NeuroGuard models.

Produces:
1. Global MRI feature importance
2. Global Clinical feature importance
3. Patient-level MRI explanations
4. Patient-level Clinical explanations
5. Combined explanation JSON reports

Methodology
-----------
MRI:
    Global:
        Gradient Boosting feature_importances_

    Local:
        Model-agnostic feature perturbation.
        Replace one feature with TRAIN median and measure the
        change in probability of the model-selected class.

Clinical:
    Global:
        Permutation importance on VALIDATION only.

    Local:
        Model-agnostic feature perturbation.
        Numeric features -> TRAIN median
        Categorical features -> TRAIN mode
        Measure probability change for the model-selected class.

IMPORTANT
---------
No model is retrained.

TEST patients are explained only after the models have already
been frozen.

Global clinical importance is calculated on VALIDATION,
not on TEST.

These explanations describe model behavior.
They are NOT causal medical explanations.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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


MRI_FEATURES_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)


CLINICAL_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clinical_model"
    / "clinical_aligned_384.csv"
)


SPLIT_PATH = (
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
    / "neuroguard_explainability"
)


GLOBAL_DIR = (
    OUTPUT_DIR
    / "global"
)


PATIENT_DIR = (
    OUTPUT_DIR
    / "patients"
)


GLOBAL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


PATIENT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


MRI_GLOBAL_CSV = (
    GLOBAL_DIR
    / "mri_global_feature_importance.csv"
)


CLINICAL_GLOBAL_CSV = (
    GLOBAL_DIR
    / "clinical_global_permutation_importance.csv"
)


PATIENT_SUMMARY_CSV = (
    OUTPUT_DIR
    / "test_patient_explanation_summary.csv"
)


SUMMARY_PATH = (
    OUTPUT_DIR
    / "explainability_summary.txt"
)


# =============================================================================
# CONFIGURATION
# =============================================================================

CLASS_ORDER = [
    "CN",
    "MCI",
    "AD",
]


RANDOM_SEED = 42


PERMUTATION_REPEATS = 30


TOP_FEATURES_PER_PATIENT = 8


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 105)
    print(text)
    print("=" * 105)


def safe_value(value):

    if pd.isna(value):
        return None

    if isinstance(
        value,
        np.generic,
    ):
        return value.item()

    return value


def probability_for_class(
    model,
    X,
    label,
):

    probabilities = model.predict_proba(
        X
    )


    classes = list(
        model.classes_
    )


    if label not in classes:

        raise RuntimeError(
            f"Class {label} missing from model classes {classes}"
        )


    index = classes.index(
        label
    )


    return float(
        probabilities[
            0,
            index
        ]
    )


# =============================================================================
# LOAD FROZEN MODELS
# =============================================================================

heading(
    "LOADING FROZEN MODELS"
)


if not MRI_MODEL_PATH.exists():

    raise FileNotFoundError(
        f"MRI model not found:\n{MRI_MODEL_PATH}"
    )


if not CLINICAL_MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Clinical model not found:\n{CLINICAL_MODEL_PATH}"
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


MRI_FEATURES = list(
    mri_package[
        "features"
    ]
)


CLINICAL_FEATURES = list(
    clinical_package[
        "all_features"
    ]
)


CLINICAL_NUMERIC = list(
    clinical_package[
        "numeric_features"
    ]
)


CLINICAL_CATEGORICAL = list(
    clinical_package[
        "categorical_features"
    ]
)


print(
    "MRI model:",
    mri_package[
        "model_name"
    ]
)


print(
    "Clinical model:",
    clinical_package[
        "model_name"
    ]
)


print(
    "MRI features:",
    len(
        MRI_FEATURES
    )
)


print(
    "Clinical features:",
    len(
        CLINICAL_FEATURES
    )
)


# =============================================================================
# LOAD DATA
# =============================================================================

heading(
    "LOADING EXPLAINABILITY DATA"
)


mri_df = pd.read_csv(
    MRI_FEATURES_PATH
)


clinical_df = pd.read_csv(
    CLINICAL_DATA_PATH
)


split_df = pd.read_csv(
    SPLIT_PATH
)


print(
    "MRI patients:",
    mri_df[
        "PTID"
    ].nunique()
)


print(
    "Clinical patients:",
    clinical_df[
        "PTID"
    ].nunique()
)


print(
    "Split patients:",
    split_df[
        "PTID"
    ].nunique()
)


# =============================================================================
# CLEAN TYPES
# =============================================================================

for feature in MRI_FEATURES:

    mri_df[
        feature
    ] = pd.to_numeric(
        mri_df[
            feature
        ],
        errors="coerce",
    ).astype(
        float
    )


for feature in CLINICAL_NUMERIC:

    clinical_df[
        feature
    ] = pd.to_numeric(
        clinical_df[
            feature
        ],
        errors="coerce",
    ).astype(
        float
    )


for feature in CLINICAL_CATEGORICAL:

    clinical_df[
        feature
    ] = (
        clinical_df[
            feature
        ]
        .astype("string")
        .str.strip()
    )


# =============================================================================
# BUILD ALIGNED TABLES
# =============================================================================

mri_aligned = split_df[
    [
        "PTID",
        "DIAGNOSIS",
        "SPLIT",
    ]
].merge(
    mri_df[
        [
            "PTID",
            "SUBJECT_QC",
        ]
        +
        MRI_FEATURES
    ],
    on="PTID",
    how="inner",
    validate="one_to_one",
)


clinical_aligned = split_df[
    [
        "PTID",
        "DIAGNOSIS",
        "SPLIT",
    ]
].merge(
    clinical_df[
        [
            "PTID",
            "VISCODE",
            "VISIT_SELECTION",
        ]
        +
        CLINICAL_FEATURES
    ],
    on="PTID",
    how="inner",
    validate="one_to_one",
)


if len(
    mri_aligned
) != 384:

    raise RuntimeError(
        f"Expected 384 aligned MRI patients, "
        f"found {len(mri_aligned)}."
    )


if len(
    clinical_aligned
) != 384:

    raise RuntimeError(
        f"Expected 384 aligned clinical patients, "
        f"found {len(clinical_aligned)}."
    )


# =============================================================================
# TRAIN REFERENCE VALUES
# =============================================================================

heading(
    "BUILDING TRAIN REFERENCE VALUES"
)


mri_train = mri_aligned[
    mri_aligned[
        "SPLIT"
    ]
    ==
    "TRAIN"
].copy()


clinical_train = clinical_aligned[
    clinical_aligned[
        "SPLIT"
    ]
    ==
    "TRAIN"
].copy()


mri_reference = {}


for feature in MRI_FEATURES:

    median_value = mri_train[
        feature
    ].median()


    if pd.isna(
        median_value
    ):

        raise RuntimeError(
            f"MRI TRAIN median is missing for feature {feature}"
        )


    mri_reference[
        feature
    ] = float(
        median_value
    )


clinical_reference = {}


for feature in CLINICAL_NUMERIC:

    median_value = clinical_train[
        feature
    ].median()


    if pd.isna(
        median_value
    ):

        clinical_reference[
            feature
        ] = None

    else:

        clinical_reference[
            feature
        ] = float(
            median_value
        )


for feature in CLINICAL_CATEGORICAL:

    modes = clinical_train[
        feature
    ].mode(
        dropna=True
    )


    if len(
        modes
    ) > 0:

        clinical_reference[
            feature
        ] = safe_value(
            modes.iloc[
                0
            ]
        )

    else:

        clinical_reference[
            feature
        ] = None


print(
    "MRI reference features:",
    len(
        mri_reference
    )
)


print(
    "Clinical reference features:",
    len(
        clinical_reference
    )
)


# =============================================================================
# GLOBAL MRI FEATURE IMPORTANCE
# =============================================================================

heading(
    "GLOBAL MRI FEATURE IMPORTANCE"
)


if not hasattr(
    mri_model,
    "feature_importances_",
):

    raise RuntimeError(
        "Frozen MRI model does not expose feature_importances_."
    )


mri_importance_df = pd.DataFrame(
    {
        "FEATURE":
            MRI_FEATURES,

        "IMPORTANCE":
            mri_model.feature_importances_,
    }
)


mri_importance_df = (
    mri_importance_df
    .sort_values(
        "IMPORTANCE",
        ascending=False,
    )
    .reset_index(
        drop=True
    )
)


mri_importance_df[
    "RANK"
] = np.arange(
    1,
    len(
        mri_importance_df
    )
    +
    1
)


mri_importance_df = mri_importance_df[
    [
        "RANK",
        "FEATURE",
        "IMPORTANCE",
    ]
]


print(
    mri_importance_df.to_string(
        index=False
    )
)


mri_importance_df.to_csv(
    MRI_GLOBAL_CSV,
    index=False,
)


# =============================================================================
# GLOBAL CLINICAL PERMUTATION IMPORTANCE
# =============================================================================

heading(
    "GLOBAL CLINICAL PERMUTATION IMPORTANCE"
)


clinical_validation = clinical_aligned[
    clinical_aligned[
        "SPLIT"
    ]
    ==
    "VALIDATION"
].copy()


X_clinical_validation = clinical_validation[
    CLINICAL_FEATURES
].copy()


y_clinical_validation = clinical_validation[
    "DIAGNOSIS"
]


permutation_result = permutation_importance(

    clinical_model,

    X_clinical_validation,

    y_clinical_validation,

    scoring="f1_macro",

    n_repeats=PERMUTATION_REPEATS,

    random_state=RANDOM_SEED,

    n_jobs=-1,
)


clinical_importance_df = pd.DataFrame(
    {
        "FEATURE":
            CLINICAL_FEATURES,

        "IMPORTANCE_MEAN":
            permutation_result.importances_mean,

        "IMPORTANCE_STD":
            permutation_result.importances_std,
    }
)


clinical_importance_df = (
    clinical_importance_df
    .sort_values(
        "IMPORTANCE_MEAN",
        ascending=False,
    )
    .reset_index(
        drop=True
    )
)


clinical_importance_df[
    "RANK"
] = np.arange(
    1,
    len(
        clinical_importance_df
    )
    +
    1
)


clinical_importance_df = clinical_importance_df[
    [
        "RANK",
        "FEATURE",
        "IMPORTANCE_MEAN",
        "IMPORTANCE_STD",
    ]
]


print(
    clinical_importance_df.to_string(
        index=False
    )
)


clinical_importance_df.to_csv(
    CLINICAL_GLOBAL_CSV,
    index=False,
)


# =============================================================================
# LOCAL MRI EXPLANATION
# =============================================================================

def explain_mri_patient(
    ptid,
):

    patient = mri_aligned[
        mri_aligned[
            "PTID"
        ]
        ==
        ptid
    ]


    if len(
        patient
    ) == 0:

        return None


    row = patient.iloc[
        0
    ]


    # IMPORTANT:
    # Explicit float dtype avoids assigning fractional medians
    # into integer DataFrame columns.
    X_original = pd.DataFrame(
        [
            {
                feature:
                    float(
                        row[
                            feature
                        ]
                    )
                for feature
                in MRI_FEATURES
            }
        ],
        dtype=float,
    )


    prediction = str(
        mri_model.predict(
            X_original.values
        )[
            0
        ]
    )


    original_probability = probability_for_class(
        mri_model,
        X_original.values,
        prediction,
    )


    feature_effects = []


    for feature in MRI_FEATURES:

        X_perturbed = X_original.copy()


        original_value = float(
            X_perturbed.iloc[
                0
            ][
                feature
            ]
        )


        replacement_value = float(
            mri_reference[
                feature
            ]
        )


        X_perturbed.loc[
            0,
            feature
        ] = replacement_value


        perturbed_probability = probability_for_class(
            mri_model,
            X_perturbed.values,
            prediction,
        )


        probability_effect = (
            original_probability
            -
            perturbed_probability
        )


        if probability_effect > 0:

            direction = (
                "SUPPORTS_PREDICTION"
            )

        elif probability_effect < 0:

            direction = (
                "OPPOSES_PREDICTION"
            )

        else:

            direction = (
                "NEUTRAL"
            )


        feature_effects.append(
            {

                "feature":
                    feature,

                "patient_value":
                    safe_value(
                        original_value
                    ),

                "reference_value":
                    safe_value(
                        replacement_value
                    ),

                "original_probability":
                    float(
                        original_probability
                    ),

                "perturbed_probability":
                    float(
                        perturbed_probability
                    ),

                "probability_effect":
                    float(
                        probability_effect
                    ),

                "absolute_effect":
                    float(
                        abs(
                            probability_effect
                        )
                    ),

                "effect_direction":
                    direction,
            }
        )


    feature_effects = sorted(
        feature_effects,
        key=lambda item: item[
            "absolute_effect"
        ],
        reverse=True,
    )


    return {

        "prediction":
            prediction,

        "prediction_probability":
            float(
                original_probability
            ),

        "mri_qc":
            safe_value(
                row[
                    "SUBJECT_QC"
                ]
            ),

        "top_feature_effects":
            feature_effects[
                :TOP_FEATURES_PER_PATIENT
            ],

        "all_feature_effects":
            feature_effects,
    }


# =============================================================================
# LOCAL CLINICAL EXPLANATION
# =============================================================================

def explain_clinical_patient(
    ptid,
):

    patient = clinical_aligned[
        clinical_aligned[
            "PTID"
        ]
        ==
        ptid
    ]


    if len(
        patient
    ) == 0:

        return None


    row = patient.iloc[
        0
    ]


    # Build a mixed-type patient row safely.
    patient_values = {}


    for feature in CLINICAL_FEATURES:

        value = row[
            feature
        ]


        if feature in CLINICAL_NUMERIC:

            if pd.isna(
                value
            ):

                patient_values[
                    feature
                ] = np.nan

            else:

                patient_values[
                    feature
                ] = float(
                    value
                )

        else:

            patient_values[
                feature
            ] = value


    X_original = pd.DataFrame(
        [
            patient_values
        ]
    )


    # Ensure numeric columns remain float.
    for feature in CLINICAL_NUMERIC:

        X_original[
            feature
        ] = pd.to_numeric(
            X_original[
                feature
            ],
            errors="coerce",
        ).astype(
            float
        )


    # Keep categorical columns as string-like columns.
    for feature in CLINICAL_CATEGORICAL:

        X_original[
            feature
        ] = X_original[
            feature
        ].astype(
            "string"
        )


    prediction = str(
        clinical_model.predict(
            X_original
        )[
            0
        ]
    )


    original_probability = probability_for_class(
        clinical_model,
        X_original,
        prediction,
    )


    feature_effects = []


    for feature in CLINICAL_FEATURES:

        replacement_value = clinical_reference[
            feature
        ]


        if replacement_value is None:

            continue


        X_perturbed = X_original.copy()


        original_value = X_perturbed.iloc[
            0
        ][
            feature
        ]


        if feature in CLINICAL_NUMERIC:

            X_perturbed.loc[
                0,
                feature
            ] = float(
                replacement_value
            )


            X_perturbed[
                feature
            ] = pd.to_numeric(
                X_perturbed[
                    feature
                ],
                errors="coerce",
            ).astype(
                float
            )

        else:

            X_perturbed.loc[
                0,
                feature
            ] = replacement_value


            X_perturbed[
                feature
            ] = X_perturbed[
                feature
            ].astype(
                "string"
            )


        perturbed_probability = probability_for_class(
            clinical_model,
            X_perturbed,
            prediction,
        )


        probability_effect = (
            original_probability
            -
            perturbed_probability
        )


        if probability_effect > 0:

            direction = (
                "SUPPORTS_PREDICTION"
            )

        elif probability_effect < 0:

            direction = (
                "OPPOSES_PREDICTION"
            )

        else:

            direction = (
                "NEUTRAL"
            )


        feature_effects.append(
            {

                "feature":
                    feature,

                "patient_value":
                    safe_value(
                        original_value
                    ),

                "reference_value":
                    safe_value(
                        replacement_value
                    ),

                "original_probability":
                    float(
                        original_probability
                    ),

                "perturbed_probability":
                    float(
                        perturbed_probability
                    ),

                "probability_effect":
                    float(
                        probability_effect
                    ),

                "absolute_effect":
                    float(
                        abs(
                            probability_effect
                        )
                    ),

                "effect_direction":
                    direction,
            }
        )


    feature_effects = sorted(
        feature_effects,
        key=lambda item: item[
            "absolute_effect"
        ],
        reverse=True,
    )


    return {

        "prediction":
            prediction,

        "prediction_probability":
            float(
                original_probability
            ),

        "visit":
            safe_value(
                row[
                    "VISCODE"
                ]
            ),

        "visit_selection":
            safe_value(
                row[
                    "VISIT_SELECTION"
                ]
            ),

        "top_feature_effects":
            feature_effects[
                :TOP_FEATURES_PER_PATIENT
            ],

        "all_feature_effects":
            feature_effects,
    }


# =============================================================================
# GENERATE HELD-OUT PATIENT EXPLANATIONS
# =============================================================================

heading(
    "GENERATING HELD-OUT PATIENT EXPLANATIONS"
)


test_patients = split_df[
    split_df[
        "SPLIT"
    ]
    ==
    "TEST"
].copy()


print(
    "Held-out patients:",
    len(
        test_patients
    )
)


summary_rows = []


for index, (_, patient) in enumerate(
    test_patients.iterrows(),
    start=1,
):

    ptid = patient[
        "PTID"
    ]


    diagnosis = patient[
        "DIAGNOSIS"
    ]


    mri_explanation = explain_mri_patient(
        ptid
    )


    clinical_explanation = explain_clinical_patient(
        ptid
    )


    if (
        mri_explanation is not None
        and
        clinical_explanation is not None
    ):

        agreement = (
            mri_explanation[
                "prediction"
            ]
            ==
            clinical_explanation[
                "prediction"
            ]
        )

    else:

        agreement = False


    explanation_report = {

        "system":
            "NeuroGuard AI",

        "ptid":
            ptid,

        "reference_diagnosis":
            diagnosis,

        "explanation_method":
            {

                "mri_global":
                    (
                        "Gradient Boosting "
                        "feature_importances_"
                    ),

                "clinical_global":
                    (
                        "Validation-set permutation importance "
                        "using macro-F1"
                    ),

                "patient_level":
                    (
                        "One-feature perturbation against TRAIN "
                        "median/mode reference values"
                    ),
            },

        "mri_explanation":
            mri_explanation,

        "clinical_explanation":
            clinical_explanation,

        "cross_modal_agreement":
            bool(
                agreement
            ),

        "interpretation_warning":
            (
                "Feature effects describe model behavior, "
                "not causal medical relationships."
            ),
    }


    output_path = (
        PATIENT_DIR
        /
        f"{ptid}_explanation.json"
    )


    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            explanation_report,
            file,
            indent=2,
        )


    top_mri = None
    top_mri_effect = None
    top_clinical = None
    top_clinical_effect = None


    if (
        mri_explanation is not None
        and
        len(
            mri_explanation[
                "top_feature_effects"
            ]
        ) > 0
    ):

        top_mri = mri_explanation[
            "top_feature_effects"
        ][
            0
        ][
            "feature"
        ]


        top_mri_effect = mri_explanation[
            "top_feature_effects"
        ][
            0
        ][
            "probability_effect"
        ]


    if (
        clinical_explanation is not None
        and
        len(
            clinical_explanation[
                "top_feature_effects"
            ]
        ) > 0
    ):

        top_clinical = clinical_explanation[
            "top_feature_effects"
        ][
            0
        ][
            "feature"
        ]


        top_clinical_effect = clinical_explanation[
            "top_feature_effects"
        ][
            0
        ][
            "probability_effect"
        ]


    summary_rows.append(
        {

            "PTID":
                ptid,

            "DIAGNOSIS":
                diagnosis,

            "MRI_PREDICTION":
                (
                    mri_explanation[
                        "prediction"
                    ]
                    if mri_explanation
                    else None
                ),

            "MRI_PROBABILITY":
                (
                    mri_explanation[
                        "prediction_probability"
                    ]
                    if mri_explanation
                    else None
                ),

            "CLINICAL_PREDICTION":
                (
                    clinical_explanation[
                        "prediction"
                    ]
                    if clinical_explanation
                    else None
                ),

            "CLINICAL_PROBABILITY":
                (
                    clinical_explanation[
                        "prediction_probability"
                    ]
                    if clinical_explanation
                    else None
                ),

            "AGREEMENT":
                agreement,

            "TOP_MRI_FEATURE":
                top_mri,

            "TOP_MRI_EFFECT":
                top_mri_effect,

            "TOP_CLINICAL_FEATURE":
                top_clinical,

            "TOP_CLINICAL_EFFECT":
                top_clinical_effect,
        }
    )


    print(
        f"[{index:02d}/{len(test_patients)}] "
        f"{ptid} | "
        f"MRI={summary_rows[-1]['MRI_PREDICTION']} | "
        f"Clinical={summary_rows[-1]['CLINICAL_PREDICTION']} | "
        f"Top MRI={top_mri} | "
        f"Top Clinical={top_clinical}"
    )


# =============================================================================
# SAVE PATIENT SUMMARY
# =============================================================================

patient_summary_df = pd.DataFrame(
    summary_rows
)


patient_summary_df.to_csv(
    PATIENT_SUMMARY_CSV,
    index=False,
)


# =============================================================================
# EXPLAINABILITY SUMMARY
# =============================================================================

heading(
    "EXPLAINABILITY SUMMARY"
)


print(
    "Top MRI features:"
)


print(
    mri_importance_df.head(
        5
    ).to_string(
        index=False
    )
)


print()


print(
    "Top Clinical features:"
)


print(
    clinical_importance_df.head(
        10
    ).to_string(
        index=False
    )
)


print()


patient_report_count = len(
    list(
        PATIENT_DIR.glob(
            "*.json"
        )
    )
)


print(
    "Patient explanation files:",
    patient_report_count
)


print(
    "Expected held-out explanation files:",
    len(
        test_patients
    )
)


# =============================================================================
# WRITE SUMMARY
# =============================================================================

summary_lines = []


summary_lines.append(
    "NEUROGUARD AI EXPLAINABILITY SUMMARY"
)


summary_lines.append(
    "=" * 75
)


summary_lines.append(
    ""
)


summary_lines.append(
    "MRI GLOBAL IMPORTANCE"
)


summary_lines.append(
    mri_importance_df.to_string(
        index=False
    )
)


summary_lines.append(
    ""
)


summary_lines.append(
    "CLINICAL GLOBAL PERMUTATION IMPORTANCE"
)


summary_lines.append(
    clinical_importance_df.to_string(
        index=False
    )
)


summary_lines.append(
    ""
)


summary_lines.append(
    f"Patient explanation reports: "
    f"{patient_report_count}"
)


summary_lines.append(
    ""
)


summary_lines.append(
    "Methodological note:"
)


summary_lines.append(
    (
        "Global clinical feature importance was calculated "
        "using the frozen validation set only. Patient-level "
        "reference values were calculated from TRAIN patients only."
    )
)


summary_lines.append(
    ""
)


summary_lines.append(
    (
        "Patient-level effects measure how the predicted-class "
        "probability changes when one feature is replaced by a "
        "TRAIN-derived reference value."
    )
)


summary_lines.append(
    ""
)


summary_lines.append(
    (
        "These feature effects describe model behavior and "
        "must not be interpreted as causal medical relationships."
    )
)


SUMMARY_PATH.write_text(
    "\n".join(
        summary_lines
    ),
    encoding="utf-8",
)


# =============================================================================
# FINAL
# =============================================================================

heading(
    "NEUROGUARD EXPLAINABILITY COMPLETE"
)


print(
    "MRI global importance:"
)

print(
    MRI_GLOBAL_CSV
)


print()


print(
    "Clinical global importance:"
)

print(
    CLINICAL_GLOBAL_CSV
)


print()


print(
    "Patient explanations:"
)

print(
    PATIENT_DIR
)


print()


print(
    "Patient summary:"
)

print(
    PATIENT_SUMMARY_CSV
)


print()


print(
    "Summary:"
)

print(
    SUMMARY_PATH
)


print()


print(
    "No models were retrained."
)