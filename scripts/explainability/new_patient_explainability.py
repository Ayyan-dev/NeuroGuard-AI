"""
new_patient_explainability.py

NEUROGUARD AI - NEW PATIENT EXPLAINABILITY
==========================================

Purpose
-------
Generate patient-level model-behavior explanations for a completely
new NeuroGuard patient.

This module reuses the SAME local explanation methodology as the
validated NeuroGuard explainability pipeline.

MRI explanation
---------------
1. Use the frozen MRI classifier.
2. Predict the patient's class.
3. Calculate probability of that predicted class.
4. Replace ONE MRI feature at a time with the TRAIN median.
5. Recalculate predicted-class probability.
6. Measure:

       original probability - perturbed probability

Positive effect:
    Patient feature SUPPORTS the model prediction.

Negative effect:
    Patient feature OPPOSES the model prediction.

Clinical explanation
--------------------
Numeric clinical features:
    Replace with TRAIN median.

Categorical clinical features:
    Replace with TRAIN mode.

Again, measure the change in probability of the model-selected class.

IMPORTANT
---------
- No model is retrained.
- Reference values come from TRAIN patients only.
- TEST patients are not used to create reference values.
- Explanations describe model behavior.
- They are NOT causal medical explanations.
- They do not override the frozen Decision Agent.

Research prototype only.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# =============================================================================
# MODEL PATHS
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


# =============================================================================
# REFERENCE DATA PATHS
# =============================================================================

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


# =============================================================================
# OUTPUT
# =============================================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "new_patient_explainability"
)


REPORT_DIR = (
    OUTPUT_DIR
    / "reports"
)


REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

TOP_FEATURES_PER_PATIENT = 8


FEATURE_LABELS = {

    # MRI
    "LEFT_ANTERIOR_VOLUME":
        "Left anterior hippocampal volume",

    "LEFT_POSTERIOR_VOLUME":
        "Left posterior hippocampal volume",

    "LEFT_TOTAL_VOLUME":
        "Left total hippocampal volume",

    "RIGHT_ANTERIOR_VOLUME":
        "Right anterior hippocampal volume",

    "RIGHT_POSTERIOR_VOLUME":
        "Right posterior hippocampal volume",

    "RIGHT_TOTAL_VOLUME":
        "Right total hippocampal volume",

    "BILATERAL_HIPPOCAMPUS_VOLUME":
        "Bilateral hippocampal volume",

    "HIPPOCAMPUS_ASYMMETRY":
        "Hippocampal asymmetry",


    # Clinical
    "MMSCORE":
        "MMSE cognitive score",

    "CDGLOBAL":
        "Clinical Dementia Rating (CDR)",

    "CDRSB":
        "CDR Sum of Boxes",

    "PTEDUCAT":
        "Years of education",

    "GENOTYPE":
        "APOE genotype",

    "PTGENDER":
        "Gender",

    "PTRACCAT":
        "Race category",

    "PTETHCAT":
        "Ethnicity category",

    "PTMARRY":
        "Marital status",

    "FHQMOMAD":
        "Maternal dementia family history",

    "FHQDADAD":
        "Paternal dementia family history",

    "FHQSIB":
        "Sibling dementia family history",

    "MH4CARD":
        "Cardiovascular medical history",

    "MH9ENDO":
        "Endocrine/metabolic medical history",

    "MH2NEURL":
        "Neurological medical history",

    "MH3HEAD":
        "Head injury medical history",

    "MHPSYCH":
        "Psychiatric medical history",
}


# =============================================================================
# HELPERS
# =============================================================================

def safe_value(
    value,
):

    if value is None:
        return None


    try:

        if pd.isna(
            value
        ):

            return None

    except Exception:

        pass


    if isinstance(
        value,
        np.generic,
    ):

        return value.item()


    return value


def is_missing(
    value,
):

    if value is None:
        return True

    try:
        result = pd.isna(value)

        if isinstance(
            result,
            (
                bool,
                np.bool_,
            ),
        ):
            return bool(result)

    except Exception:
        pass

    return False


def clean_categorical_value(
    value,
):

    if is_missing(value):
        return np.nan

    cleaned = str(value).strip()

    if cleaned == "":
        return np.nan

    return cleaned


def feature_label(
    feature,
):

    return FEATURE_LABELS.get(
        feature,
        feature,
    )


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


def effect_direction(
    probability_effect,
):

    if probability_effect > 0:

        return (
            "SUPPORTS_PREDICTION"
        )


    if probability_effect < 0:

        return (
            "OPPOSES_PREDICTION"
        )


    return (
        "NEUTRAL"
    )


# =============================================================================
# VALIDATE REQUIRED FILES
# =============================================================================

for path, description in [

    (
        MRI_MODEL_PATH,
        "MRI model",
    ),

    (
        CLINICAL_MODEL_PATH,
        "Clinical model",
    ),

    (
        MRI_FEATURES_PATH,
        "MRI feature dataset",
    ),

    (
        CLINICAL_DATA_PATH,
        "Clinical dataset",
    ),

    (
        SPLIT_PATH,
        "Frozen patient split",
    ),

]:

    if not path.exists():

        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )


# =============================================================================
# LOAD FROZEN MODELS
# =============================================================================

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


# =============================================================================
# LOAD REFERENCE DATA
# =============================================================================

mri_df = pd.read_csv(
    MRI_FEATURES_PATH
)


clinical_df = pd.read_csv(
    CLINICAL_DATA_PATH
)


split_df = pd.read_csv(
    SPLIT_PATH
)


# =============================================================================
# NORMALIZE REFERENCE DATA TYPES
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
    ] = pd.Series(
        [
            clean_categorical_value(value)
            for value
            in clinical_df[feature].tolist()
        ],
        index=clinical_df.index,
        dtype=object,
    )


# =============================================================================
# ALIGN TRAIN DATA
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
        ]
        +
        CLINICAL_FEATURES
    ],

    on="PTID",

    how="inner",

    validate="one_to_one",
)


# =============================================================================
# TRAIN REFERENCE VALUES
# =============================================================================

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


# =============================================================================
# MRI TRAIN MEDIANS
# =============================================================================

MRI_REFERENCE = {}


for feature in MRI_FEATURES:

    value = mri_train[
        feature
    ].median()


    if pd.isna(
        value
    ):

        raise RuntimeError(
            f"MRI TRAIN median missing for {feature}"
        )


    MRI_REFERENCE[
        feature
    ] = float(
        value
    )


# =============================================================================
# CLINICAL TRAIN REFERENCES
# =============================================================================

CLINICAL_REFERENCE = {}


for feature in CLINICAL_NUMERIC:

    value = clinical_train[
        feature
    ].median()


    if pd.isna(
        value
    ):

        CLINICAL_REFERENCE[
            feature
        ] = None

    else:

        CLINICAL_REFERENCE[
            feature
        ] = float(
            value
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

        CLINICAL_REFERENCE[
            feature
        ] = safe_value(
            modes.iloc[
                0
            ]
        )

    else:

        CLINICAL_REFERENCE[
            feature
        ] = None


# =============================================================================
# VALIDATE NEW MRI INPUT
# =============================================================================

def validate_mri_features(
    mri_features,
):

    missing = [
        feature
        for feature
        in MRI_FEATURES
        if feature not in mri_features
    ]


    if missing:

        raise ValueError(
            "New-patient MRI input is missing:\n"
            +
            "\n".join(
                f"  - {feature}"
                for feature
                in missing
            )
        )


# =============================================================================
# VALIDATE NEW CLINICAL INPUT
# =============================================================================

def validate_clinical_features(
    clinical_input,
):

    missing = [
        feature
        for feature
        in CLINICAL_FEATURES
        if feature not in clinical_input
    ]


    if missing:

        raise ValueError(
            "New-patient clinical input is missing:\n"
            +
            "\n".join(
                f"  - {feature}"
                for feature
                in missing
            )
        )


# =============================================================================
# NEW-PATIENT MRI EXPLANATION
# =============================================================================

def explain_new_patient_mri(
    mri_features,
    expected_prediction=None,
    mri_qc=None,
):

    validate_mri_features(
        mri_features
    )


    values = {}


    for feature in MRI_FEATURES:

        value = mri_features.get(
            feature
        )


        if value is None:

            raise ValueError(
                f"MRI feature {feature} cannot be None."
            )


        values[
            feature
        ] = float(
            value
        )


    X_original = pd.DataFrame(
        [
            values
        ],
        columns=MRI_FEATURES,
        dtype=float,
    )


    model_prediction = str(
        mri_model.predict(
            X_original.values
        )[
            0
        ]
    )


    if (
        expected_prediction is not None
        and
        str(
            expected_prediction
        )
        !=
        model_prediction
    ):

        raise RuntimeError(
            "MRI XAI prediction mismatch. "
            f"Agent={expected_prediction}, "
            f"XAI={model_prediction}"
        )


    original_probability = probability_for_class(
        mri_model,
        X_original.values,
        model_prediction,
    )


    feature_effects = []


    for feature in MRI_FEATURES:

        X_perturbed = X_original.copy()


        patient_value = float(
            X_original.loc[
                0,
                feature
            ]
        )


        reference_value = float(
            MRI_REFERENCE[
                feature
            ]
        )


        X_perturbed.loc[
            0,
            feature
        ] = reference_value


        perturbed_probability = probability_for_class(
            mri_model,
            X_perturbed.values,
            model_prediction,
        )


        probability_effect = float(
            original_probability
            -
            perturbed_probability
        )


        feature_effects.append(
            {
                "feature":
                    feature,

                "feature_label":
                    feature_label(
                        feature
                    ),

                "patient_value":
                    safe_value(
                        patient_value
                    ),

                "reference_value":
                    safe_value(
                        reference_value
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
                    probability_effect,

                "absolute_effect":
                    float(
                        abs(
                            probability_effect
                        )
                    ),

                "effect_direction":
                    effect_direction(
                        probability_effect
                    ),
            }
        )


    feature_effects = sorted(
        feature_effects,
        key=lambda item:
            item[
                "absolute_effect"
            ],
        reverse=True,
    )


    return {
        "status":
            "OK",

        "prediction":
            model_prediction,

        "prediction_probability":
            float(
                original_probability
            ),

        "mri_qc":
            mri_qc,

        "reference_source":
            "TRAIN_MEDIAN",

        "top_feature_effects":
            feature_effects[
                :TOP_FEATURES_PER_PATIENT
            ],

        "all_feature_effects":
            feature_effects,

        "warning":
            (
                "MRI feature effects describe how the frozen model "
                "responds when individual features are replaced with "
                "TRAIN-derived reference values. They do not establish "
                "causal medical relationships."
            ),
    }


# =============================================================================
# PREPARE NEW CLINICAL ROW
# =============================================================================

def prepare_new_clinical_dataframe(
    clinical_input,
):

    validate_clinical_features(
        clinical_input
    )

    patient_values = {}

    for feature in CLINICAL_FEATURES:

        value = clinical_input.get(
            feature
        )

        if feature in CLINICAL_NUMERIC:

            if is_missing(value):

                patient_values[
                    feature
                ] = np.nan

            else:

                try:
                    patient_values[
                        feature
                    ] = float(value)

                except (
                    TypeError,
                    ValueError,
                ):
                    patient_values[
                        feature
                    ] = np.nan

        else:

            patient_values[
                feature
            ] = clean_categorical_value(
                value
            )

    X = pd.DataFrame(
        [
            patient_values
        ],
        columns=CLINICAL_FEATURES,
    )

    for feature in CLINICAL_NUMERIC:

        X[
            feature
        ] = pd.to_numeric(
            X[
                feature
            ],
            errors="coerce",
        ).astype(
            float
        )

    for feature in CLINICAL_CATEGORICAL:

        X[
            feature
        ] = pd.Series(
            [
                clean_categorical_value(value)
                for value
                in X[feature].tolist()
            ],
            index=X.index,
            dtype=object,
        )

    # Final protection against pandas.NA reaching sklearn.
    X = X.replace(
        {
            pd.NA: np.nan,
        }
    )

    return X


# =============================================================================
# NEW-PATIENT CLINICAL EXPLANATION
# =============================================================================

def explain_new_patient_clinical(
    clinical_input,
    expected_prediction=None,
):

    X_original = prepare_new_clinical_dataframe(
        clinical_input
    )


    model_prediction = str(
        clinical_model.predict(
            X_original
        )[
            0
        ]
    )


    if (
        expected_prediction is not None
        and
        str(
            expected_prediction
        )
        !=
        model_prediction
    ):

        raise RuntimeError(
            "Clinical XAI prediction mismatch. "
            f"Agent={expected_prediction}, "
            f"XAI={model_prediction}"
        )


    original_probability = probability_for_class(
        clinical_model,
        X_original,
        model_prediction,
    )


    feature_effects = []


    for feature in CLINICAL_FEATURES:

        reference_value = CLINICAL_REFERENCE.get(
            feature
        )


        if reference_value is None:

            continue


        X_perturbed = X_original.copy()


        patient_value = X_original.iloc[
            0
        ][
            feature
        ]


        # =====================================================================
        # NUMERIC
        # =====================================================================

        if feature in CLINICAL_NUMERIC:

            X_perturbed.loc[
                0,
                feature
            ] = float(
                reference_value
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


        # =====================================================================
        # CATEGORICAL
        # =====================================================================

        else:

            X_perturbed.loc[
                0,
                feature
            ] = reference_value


            X_perturbed[
                feature
            ] = pd.Series(
                [
                    clean_categorical_value(value)
                    for value
                    in X_perturbed[feature].tolist()
                ],
                index=X_perturbed.index,
                dtype=object,
            )


        perturbed_probability = probability_for_class(
            clinical_model,
            X_perturbed,
            model_prediction,
        )


        probability_effect = float(
            original_probability
            -
            perturbed_probability
        )


        feature_effects.append(
            {
                "feature":
                    feature,

                "feature_label":
                    feature_label(
                        feature
                    ),

                "patient_value":
                    safe_value(
                        patient_value
                    ),

                "reference_value":
                    safe_value(
                        reference_value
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
                    probability_effect,

                "absolute_effect":
                    float(
                        abs(
                            probability_effect
                        )
                    ),

                "effect_direction":
                    effect_direction(
                        probability_effect
                    ),
            }
        )


    feature_effects = sorted(
        feature_effects,
        key=lambda item:
            item[
                "absolute_effect"
            ],
        reverse=True,
    )


    return {
        "status":
            "OK",

        "prediction":
            model_prediction,

        "prediction_probability":
            float(
                original_probability
            ),

        "reference_source":
            (
                "TRAIN_MEDIAN_NUMERIC_"
                "TRAIN_MODE_CATEGORICAL"
            ),

        "top_feature_effects":
            feature_effects[
                :TOP_FEATURES_PER_PATIENT
            ],

        "all_feature_effects":
            feature_effects,

        "warning":
            (
                "Clinical feature effects describe how the frozen "
                "model responds when individual features are replaced "
                "with TRAIN-derived reference values. They do not "
                "establish causal medical relationships."
            ),
    }


# =============================================================================
# COMBINED EXPLANATION
# =============================================================================

def build_combined_explanation(
    final_prediction,
    mri_explanation,
    clinical_explanation,
    review_required=None,
    policy_status=None,
):

    parts = []


    parts.append(
        (
            f"The final NeuroGuard prediction is "
            f"{final_prediction}."
        )
    )


    # =========================================================================
    # CLINICAL
    # =========================================================================

    if (
        clinical_explanation
        and
        clinical_explanation.get(
            "status"
        )
        ==
        "OK"
    ):

        probability = clinical_explanation[
            "prediction_probability"
        ]


        top_features = clinical_explanation.get(
            "top_feature_effects",
            [],
        )[
            :3
        ]


        labels = [
            item.get(
                "feature_label",
                item[
                    "feature"
                ],
            )
            for item
            in top_features
        ]


        parts.append(
            (
                f"The Clinical Agent predicts "
                f"{clinical_explanation['prediction']} "
                f"with reported probability "
                f"{100.0 * probability:.1f}%."
            )
        )


        if labels:

            parts.append(
                (
                    "The strongest patient-level clinical "
                    "model-behavior signals include "
                    +
                    ", ".join(
                        labels
                    )
                    +
                    "."
                )
            )


    # =========================================================================
    # MRI
    # =========================================================================

    if (
        mri_explanation
        and
        mri_explanation.get(
            "status"
        )
        ==
        "OK"
    ):

        probability = mri_explanation[
            "prediction_probability"
        ]


        top_features = mri_explanation.get(
            "top_feature_effects",
            [],
        )[
            :3
        ]


        labels = [
            item.get(
                "feature_label",
                item[
                    "feature"
                ],
            )
            for item
            in top_features
        ]


        parts.append(
            (
                f"The MRI Agent predicts "
                f"{mri_explanation['prediction']} "
                f"with reported probability "
                f"{100.0 * probability:.1f}%."
            )
        )


        if labels:

            parts.append(
                (
                    "Important MRI model-behavior features include "
                    +
                    ", ".join(
                        labels
                    )
                    +
                    "."
                )
            )


    # =========================================================================
    # CROSS-MODAL AGREEMENT
    # =========================================================================

    if (
        mri_explanation
        and
        clinical_explanation
        and
        mri_explanation.get(
            "prediction"
        )
        is not None
        and
        clinical_explanation.get(
            "prediction"
        )
        is not None
    ):

        if (
            mri_explanation[
                "prediction"
            ]
            ==
            clinical_explanation[
                "prediction"
            ]
        ):

            parts.append(
                (
                    "MRI and clinical model predictions agree "
                    "on the predicted class."
                )
            )

        else:

            parts.append(
                (
                    "MRI and clinical model predictions disagree. "
                    "This cross-modal disagreement should be interpreted "
                    "together with the NeuroGuard review policy."
                )
            )


    # =========================================================================
    # REVIEW POLICY
    # =========================================================================

    if review_required is True:

        parts.append(
            (
                "The frozen Decision Agent requires this case "
                "to be reviewed."
            )
        )


    elif review_required is False:

        parts.append(
            (
                "The frozen Decision Agent does not currently "
                "require manual review under the validation-selected "
                "policy."
            )
        )


    if policy_status:

        parts.append(
            (
                f"The decision policy status is "
                f"{policy_status}."
            )
        )


    return " ".join(
        parts
    )


# =============================================================================
# MAIN NEW-PATIENT XAI
# =============================================================================

def explain_new_patient(
    patient_id,
    mri_features,
    clinical_input,
    mri_prediction=None,
    clinical_prediction=None,
    final_prediction=None,
    mri_qc=None,
    review_required=None,
    policy_status=None,
):

    mri_explanation = explain_new_patient_mri(
        mri_features=mri_features,
        expected_prediction=mri_prediction,
        mri_qc=mri_qc,
    )


    clinical_explanation = explain_new_patient_clinical(
        clinical_input=clinical_input,
        expected_prediction=clinical_prediction,
    )


    if final_prediction is None:

        final_prediction = clinical_explanation[
            "prediction"
        ]


    agreement = (
        mri_explanation[
            "prediction"
        ]
        ==
        clinical_explanation[
            "prediction"
        ]
    )


    combined_explanation = build_combined_explanation(
        final_prediction=final_prediction,
        mri_explanation=mri_explanation,
        clinical_explanation=clinical_explanation,
        review_required=review_required,
        policy_status=policy_status,
    )


    return {
        "status":
            "OK",

        "patient_id":
            patient_id,

        "method":
            {
                "mri":
                    (
                        "One-feature perturbation against "
                        "TRAIN median values"
                    ),

                "clinical_numeric":
                    (
                        "One-feature perturbation against "
                        "TRAIN median values"
                    ),

                "clinical_categorical":
                    (
                        "One-feature perturbation against "
                        "TRAIN mode values"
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

        "combined_explanation":
            combined_explanation,

        "interpretation_warning":
            (
                "Feature effects describe how the trained models "
                "respond to feature perturbations. They do not "
                "establish causal medical relationships."
            ),
    }


# =============================================================================
# SAVE
# =============================================================================

def save_new_patient_explanation(
    explanation,
):

    patient_id = str(
        explanation[
            "patient_id"
        ]
    )


    safe_id = (
        patient_id
        .replace(
            "/",
            "_",
        )
        .replace(
            "\\",
            "_",
        )
        .replace(
            " ",
            "_",
        )
    )


    output_path = (
        REPORT_DIR
        /
        f"{safe_id}_new_patient_explanation.json"
    )


    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            explanation,
            file,
            indent=2,
            ensure_ascii=False,
        )


    return output_path