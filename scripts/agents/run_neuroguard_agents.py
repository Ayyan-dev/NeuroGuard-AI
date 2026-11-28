"""
run_neuroguard_agents.py

NEUROGUARD AI - EXPLAINABLE MULTI-AGENT INFERENCE SYSTEM
========================================================

Agents
------
1. MRI Agent
   - loads frozen MRI Gradient Boosting model
   - reads hippocampal features
   - predicts CN / MCI / AD
   - reports probabilities
   - reports structural MRI evidence

2. Clinical Agent
   - loads frozen Clinical RBF-SVM model
   - reproduces training-time feature representation
   - predicts CN / MCI / AD
   - reports probabilities
   - reports clinical evidence

3. Decision Agent
   - compares MRI and Clinical predictions
   - keeps Clinical Agent as validated primary branch
   - uses frozen validation-selected review threshold
   - flags low-confidence agreement and disagreement for review

4. Explainability Agent
   - loads pre-generated XAI explanation JSON
   - extracts important MRI features
   - extracts important clinical features
   - generates human-readable model-behavior explanation
   - reports cross-modal interpretation

Review Policy
-------------
The review threshold was selected using VALIDATION data only.

Frozen clinical confidence threshold:
    0.50

If MRI and Clinical agree AND Clinical confidence >= 0.50:
    AGREEMENT_HIGH_CONFIDENCE
    Review required = False

If MRI and Clinical agree BUT Clinical confidence < 0.50:
    AGREEMENT_LOW_CONFIDENCE
    Review required = True

If MRI and Clinical disagree:
    DISAGREEMENT_REVIEW
    Review required = True

Clinical prediction remains the primary final prediction.

Output
------
JSON patient report:

data/processed/neuroguard_agents/reports/

IMPORTANT
---------
Research decision-support prototype only.

The explanations describe learned model behavior.
They do NOT establish causal medical relationships.

Not intended to replace assessment by qualified healthcare professionals.
"""

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd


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


XAI_PATIENT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "neuroguard_explainability"
    / "patients"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "neuroguard_agents"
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

CLASS_ORDER = [
    "CN",
    "MCI",
    "AD",
]


# IMPORTANT:
# This threshold was selected using VALIDATION data only.
#
# Do NOT modify this threshold after inspecting final TEST results.
#
CLINICAL_REVIEW_THRESHOLD = 0.50


TOP_MRI_EXPLANATION_FEATURES = 3

TOP_CLINICAL_EXPLANATION_FEATURES = 5


# =============================================================================
# FEATURE DISPLAY NAMES
# =============================================================================

FEATURE_DISPLAY_NAMES = {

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
}


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 100)
    print(text)
    print("=" * 100)


def safe_value(value):

    if pd.isna(value):
        return None

    if isinstance(
        value,
        np.generic,
    ):
        return value.item()

    return value


def feature_display_name(feature):

    return FEATURE_DISPLAY_NAMES.get(
        feature,
        feature,
    )


def align_probabilities(
    probabilities,
    model_classes,
):

    model_classes = list(
        model_classes
    )


    aligned = {}


    for label in CLASS_ORDER:

        if label not in model_classes:

            raise RuntimeError(
                f"Missing class {label} "
                f"in model classes {model_classes}"
            )


        index = model_classes.index(
            label
        )


        aligned[
            label
        ] = float(
            probabilities[
                index
            ]
        )


    return aligned


def probability_percent(value):

    if value is None:

        return "N/A"


    return (
        f"{100.0 * float(value):.1f}%"
    )


# =============================================================================
# LOAD FROZEN MODELS
# =============================================================================

heading(
    "LOADING FROZEN NEUROGUARD MODELS"
)


if not MRI_MODEL_PATH.exists():

    raise FileNotFoundError(
        f"MRI model missing:\n"
        f"{MRI_MODEL_PATH}"
    )


if not CLINICAL_MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Clinical model missing:\n"
        f"{CLINICAL_MODEL_PATH}"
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


CLINICAL_NUMERIC_FEATURES = list(
    clinical_package[
        "numeric_features"
    ]
)


CLINICAL_CATEGORICAL_FEATURES = list(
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
    "Clinical feature set:",
    clinical_package[
        "feature_set"
    ]
)


print(
    "Frozen clinical review threshold:",
    f"{CLINICAL_REVIEW_THRESHOLD:.2f}"
)


# =============================================================================
# LOAD PATIENT DATA
# =============================================================================

heading(
    "LOADING PATIENT DATA"
)


mri_df = pd.read_csv(
    MRI_FEATURES_PATH
)


clinical_df = pd.read_csv(
    CLINICAL_DATA_PATH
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


common_ptids = sorted(
    set(
        mri_df[
            "PTID"
        ]
    )
    &
    set(
        clinical_df[
            "PTID"
        ]
    )
)


print(
    "Common patients:",
    len(
        common_ptids
    )
)


print(
    "Explainability directory:",
    XAI_PATIENT_DIR
)


# =============================================================================
# MRI AGENT
# =============================================================================

def run_mri_agent(
    ptid,
):

    patient = mri_df[
        mri_df[
            "PTID"
        ]
        ==
        ptid
    ]


    if len(
        patient
    ) == 0:

        return {

            "status":
                "NO_MRI_DATA",

            "prediction":
                None,

            "probabilities":
                None,

            "confidence":
                None,

            "evidence":
                None,
        }


    row = patient.iloc[
        0
    ]


    X = pd.DataFrame(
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


    # -------------------------------------------------------------------------
    # Actual frozen MRI classifier decision.
    # -------------------------------------------------------------------------

    prediction = str(
        mri_model.predict(
            X.values
        )[
            0
        ]
    )


    probability_array = mri_model.predict_proba(
        X.values
    )[
        0
    ]


    probabilities = align_probabilities(
        probability_array,
        mri_model.classes_,
    )


    confidence = float(
        probabilities[
            prediction
        ]
    )


    evidence = {

        "left_anterior_volume":
            safe_value(
                row[
                    "LEFT_ANTERIOR_VOLUME"
                ]
            ),

        "left_posterior_volume":
            safe_value(
                row[
                    "LEFT_POSTERIOR_VOLUME"
                ]
            ),

        "left_total_volume":
            safe_value(
                row[
                    "LEFT_TOTAL_VOLUME"
                ]
            ),

        "right_anterior_volume":
            safe_value(
                row[
                    "RIGHT_ANTERIOR_VOLUME"
                ]
            ),

        "right_posterior_volume":
            safe_value(
                row[
                    "RIGHT_POSTERIOR_VOLUME"
                ]
            ),

        "right_total_volume":
            safe_value(
                row[
                    "RIGHT_TOTAL_VOLUME"
                ]
            ),

        "bilateral_hippocampus_volume":
            safe_value(
                row[
                    "BILATERAL_HIPPOCAMPUS_VOLUME"
                ]
            ),

        "hippocampus_asymmetry":
            safe_value(
                row[
                    "HIPPOCAMPUS_ASYMMETRY"
                ]
            ),

        "mri_qc":
            safe_value(
                row[
                    "SUBJECT_QC"
                ]
            ),
    }


    return {

        "status":
            "OK",

        "prediction":
            prediction,

        "probabilities":
            probabilities,

        "confidence":
            confidence,

        "evidence":
            evidence,
    }


# =============================================================================
# CLINICAL AGENT
# =============================================================================

def run_clinical_agent(
    ptid,
):

    patient = clinical_df[
        clinical_df[
            "PTID"
        ]
        ==
        ptid
    ]


    if len(
        patient
    ) == 0:

        return {

            "status":
                "NO_CLINICAL_DATA",

            "prediction":
                None,

            "probabilities":
                None,

            "confidence":
                None,

            "evidence":
                None,
        }


    row = patient.iloc[
        0
    ]


    patient_values = {}


    for feature in CLINICAL_FEATURES:

        value = row[
            feature
        ]


        if feature in CLINICAL_NUMERIC_FEATURES:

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


    X = pd.DataFrame(
        [
            patient_values
        ]
    )


    # -------------------------------------------------------------------------
    # Reproduce training representation exactly.
    # -------------------------------------------------------------------------

    for feature in CLINICAL_NUMERIC_FEATURES:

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


    for feature in CLINICAL_CATEGORICAL_FEATURES:

        X[
            feature
        ] = (
            X[
                feature
            ]
            .astype(
                "string"
            )
            .str.strip()
        )


    # -------------------------------------------------------------------------
    # Actual frozen RBF-SVM classifier decision.
    # -------------------------------------------------------------------------

    prediction = str(
        clinical_model.predict(
            X
        )[
            0
        ]
    )


    probabilities_raw = clinical_model.predict_proba(
        X
    )[
        0
    ]


    probabilities = align_probabilities(
        probabilities_raw,
        clinical_model.classes_,
    )


    confidence = float(
        probabilities[
            prediction
        ]
    )


    evidence = {

        "MMSCORE":
            safe_value(
                row.get(
                    "MMSCORE"
                )
            ),

        "CDGLOBAL":
            safe_value(
                row.get(
                    "CDGLOBAL"
                )
            ),

        "CDRSB":
            safe_value(
                row.get(
                    "CDRSB"
                )
            ),

        "GENOTYPE":
            safe_value(
                row.get(
                    "GENOTYPE"
                )
            ),

        "PTGENDER":
            safe_value(
                row.get(
                    "PTGENDER"
                )
            ),

        "PTEDUCAT":
            safe_value(
                row.get(
                    "PTEDUCAT"
                )
            ),

        "PTRACCAT":
            safe_value(
                row.get(
                    "PTRACCAT"
                )
            ),

        "PTETHCAT":
            safe_value(
                row.get(
                    "PTETHCAT"
                )
            ),

        "PTMARRY":
            safe_value(
                row.get(
                    "PTMARRY"
                )
            ),

        "FHQMOMAD":
            safe_value(
                row.get(
                    "FHQMOMAD"
                )
            ),

        "FHQDADAD":
            safe_value(
                row.get(
                    "FHQDADAD"
                )
            ),

        "FHQSIB":
            safe_value(
                row.get(
                    "FHQSIB"
                )
            ),

        "MH4CARD":
            safe_value(
                row.get(
                    "MH4CARD"
                )
            ),

        "MH9ENDO":
            safe_value(
                row.get(
                    "MH9ENDO"
                )
            ),

        "MH2NEURL":
            safe_value(
                row.get(
                    "MH2NEURL"
                )
            ),

        "MH3HEAD":
            safe_value(
                row.get(
                    "MH3HEAD"
                )
            ),

        "MHPSYCH":
            safe_value(
                row.get(
                    "MHPSYCH"
                )
            ),

        "visit":
            safe_value(
                row.get(
                    "VISCODE"
                )
            ),

        "visit_selection":
            safe_value(
                row.get(
                    "VISIT_SELECTION"
                )
            ),
    }


    return {

        "status":
            "OK",

        "prediction":
            prediction,

        "probabilities":
            probabilities,

        "confidence":
            confidence,

        "evidence":
            evidence,
    }


# =============================================================================
# DECISION AGENT
# =============================================================================

def run_decision_agent(
    mri_result,
    clinical_result,
):

    mri_ok = (
        mri_result[
            "status"
        ]
        ==
        "OK"
    )


    clinical_ok = (
        clinical_result[
            "status"
        ]
        ==
        "OK"
    )


    # =========================================================================
    # NO DATA
    # =========================================================================

    if not mri_ok and not clinical_ok:

        return {

            "final_prediction":
                None,

            "confidence":
                None,

            "agreement_status":
                "NO_DATA",

            "review_required":
                True,

            "review_threshold":
                CLINICAL_REVIEW_THRESHOLD,

            "decision_basis":
                (
                    "No usable MRI or clinical data are "
                    "available for this patient."
                ),
        }


    # =========================================================================
    # CLINICAL ONLY
    # =========================================================================

    if clinical_ok and not mri_ok:

        return {

            "final_prediction":
                clinical_result[
                    "prediction"
                ],

            "confidence":
                clinical_result[
                    "confidence"
                ],

            "agreement_status":
                "CLINICAL_ONLY_REVIEW",

            "review_required":
                True,

            "review_threshold":
                CLINICAL_REVIEW_THRESHOLD,

            "decision_basis":
                (
                    "The Clinical Agent produced a prediction, "
                    "but MRI evidence is unavailable. "
                    "The clinical prediction is retained as the "
                    "primary output, but the incomplete multimodal "
                    "case is flagged for review."
                ),
        }


    # =========================================================================
    # MRI ONLY
    # =========================================================================

    if mri_ok and not clinical_ok:

        return {

            "final_prediction":
                mri_result[
                    "prediction"
                ],

            "confidence":
                mri_result[
                    "confidence"
                ],

            "agreement_status":
                "MRI_ONLY_REVIEW",

            "review_required":
                True,

            "review_threshold":
                CLINICAL_REVIEW_THRESHOLD,

            "decision_basis":
                (
                    "Clinical evidence is unavailable. "
                    "The MRI prediction is displayed as structural "
                    "decision-support evidence only, and the case "
                    "requires review."
                ),
        }


    # =========================================================================
    # BOTH MODALITIES AVAILABLE
    # =========================================================================

    mri_prediction = mri_result[
        "prediction"
    ]


    clinical_prediction = clinical_result[
        "prediction"
    ]


    clinical_confidence = float(
        clinical_result[
            "confidence"
        ]
    )


    same_prediction = (
        mri_prediction
        ==
        clinical_prediction
    )


    # =========================================================================
    # AGENTS AGREE
    # =========================================================================

    if same_prediction:

        final_prediction = clinical_prediction


        # =====================================================================
        # HIGH-CONFIDENCE AGREEMENT
        # =====================================================================

        if (
            clinical_confidence
            >=
            CLINICAL_REVIEW_THRESHOLD
        ):

            return {

                "final_prediction":
                    final_prediction,

                "confidence":
                    clinical_confidence,

                "agreement_status":
                    "AGREEMENT_HIGH_CONFIDENCE",

                "review_required":
                    False,

                "review_threshold":
                    CLINICAL_REVIEW_THRESHOLD,

                "decision_basis":
                    (
                        f"Both agents predict {final_prediction}. "
                        f"Clinical confidence is "
                        f"{clinical_confidence:.4f}, which meets "
                        f"the frozen validation-selected review "
                        f"threshold of "
                        f"{CLINICAL_REVIEW_THRESHOLD:.2f}. "
                        "The Clinical Agent provides the primary "
                        "decision evidence and MRI provides "
                        "independent structural support."
                    ),
            }


        # =====================================================================
        # LOW-CONFIDENCE AGREEMENT
        # =====================================================================

        return {

            "final_prediction":
                final_prediction,

            "confidence":
                clinical_confidence,

            "agreement_status":
                "AGREEMENT_LOW_CONFIDENCE",

            "review_required":
                True,

            "review_threshold":
                CLINICAL_REVIEW_THRESHOLD,

            "decision_basis":
                (
                    f"Both agents predict {final_prediction}, "
                    f"but Clinical Agent confidence is "
                    f"{clinical_confidence:.4f}, below the "
                    f"frozen validation-selected review threshold "
                    f"of {CLINICAL_REVIEW_THRESHOLD:.2f}. "
                    "The prediction is retained, but the case "
                    "requires review."
                ),
        }


    # =========================================================================
    # AGENTS DISAGREE
    # =========================================================================

    return {

        "final_prediction":
            clinical_prediction,

        "confidence":
            clinical_confidence,

        "agreement_status":
            "DISAGREEMENT_REVIEW",

        "review_required":
            True,

        "review_threshold":
            CLINICAL_REVIEW_THRESHOLD,

        "decision_basis":
            (
                f"Clinical Agent predicts "
                f"{clinical_prediction} while MRI Agent predicts "
                f"{mri_prediction}. "
                "The Clinical Agent prediction is retained because "
                "it is the stronger validated primary branch, "
                "but cross-modal disagreement requires review."
            ),
    }


# =============================================================================
# EXPLAINABILITY AGENT
# =============================================================================

def run_explainability_agent(
    ptid,
    mri_result,
    clinical_result,
    decision_result,
):

    explanation_path = (
        XAI_PATIENT_DIR
        /
        f"{ptid}_explanation.json"
    )


    if not explanation_path.exists():

        return {

            "status":
                "NO_XAI_REPORT",

            "mri_explanation":
                None,

            "clinical_explanation":
                None,

            "combined_explanation":
                (
                    "Pre-generated explainability data "
                    "are unavailable for this patient."
                ),

            "method_warning":
                (
                    "No model-behavior explanation available."
                ),
        }


    with open(
        explanation_path,
        "r",
        encoding="utf-8",
    ) as file:

        xai_data = json.load(
            file
        )


    mri_xai = xai_data.get(
        "mri_explanation"
    )


    clinical_xai = xai_data.get(
        "clinical_explanation"
    )


    # =========================================================================
    # CONSISTENCY CHECK
    # =========================================================================

    if (
        mri_xai is not None
        and
        mri_result[
            "prediction"
        ]
        is not None
        and
        mri_xai.get(
            "prediction"
        )
        !=
        mri_result[
            "prediction"
        ]
    ):

        raise RuntimeError(
            f"MRI XAI prediction mismatch for {ptid}: "
            f"Agent={mri_result['prediction']} "
            f"XAI={mri_xai.get('prediction')}"
        )


    if (
        clinical_xai is not None
        and
        clinical_result[
            "prediction"
        ]
        is not None
        and
        clinical_xai.get(
            "prediction"
        )
        !=
        clinical_result[
            "prediction"
        ]
    ):

        raise RuntimeError(
            f"Clinical XAI prediction mismatch for {ptid}: "
            f"Agent={clinical_result['prediction']} "
            f"XAI={clinical_xai.get('prediction')}"
        )


    # =========================================================================
    # MRI FEATURE EXPLANATIONS
    # =========================================================================

    mri_features = []


    if mri_xai is not None:

        effects = mri_xai.get(
            "top_feature_effects",
            []
        )


        for effect in effects[
            :TOP_MRI_EXPLANATION_FEATURES
        ]:

            mri_features.append(
                {

                    "feature":
                        effect.get(
                            "feature"
                        ),

                    "display_name":
                        feature_display_name(
                            effect.get(
                                "feature"
                            )
                        ),

                    "patient_value":
                        effect.get(
                            "patient_value"
                        ),

                    "reference_value":
                        effect.get(
                            "reference_value"
                        ),

                    "probability_effect":
                        effect.get(
                            "probability_effect"
                        ),

                    "effect_direction":
                        effect.get(
                            "effect_direction"
                        ),
                }
            )


    # =========================================================================
    # CLINICAL FEATURE EXPLANATIONS
    # =========================================================================

    clinical_features = []


    if clinical_xai is not None:

        effects = clinical_xai.get(
            "top_feature_effects",
            []
        )


        for effect in effects[
            :TOP_CLINICAL_EXPLANATION_FEATURES
        ]:

            clinical_features.append(
                {

                    "feature":
                        effect.get(
                            "feature"
                        ),

                    "display_name":
                        feature_display_name(
                            effect.get(
                                "feature"
                            )
                        ),

                    "patient_value":
                        effect.get(
                            "patient_value"
                        ),

                    "reference_value":
                        effect.get(
                            "reference_value"
                        ),

                    "probability_effect":
                        effect.get(
                            "probability_effect"
                        ),

                    "effect_direction":
                        effect.get(
                            "effect_direction"
                        ),
                }
            )


    # =========================================================================
    # HUMAN-READABLE EXPLANATION
    # =========================================================================

    explanation_parts = []


    final_prediction = decision_result[
        "final_prediction"
    ]


    if final_prediction is not None:

        explanation_parts.append(
            (
                f"The final NeuroGuard prediction is "
                f"{final_prediction}."
            )
        )


    if clinical_result[
        "status"
    ] == "OK":

        explanation_parts.append(
            (
                f"The Clinical Agent predicts "
                f"{clinical_result['prediction']} "
                f"with reported probability "
                f"{probability_percent(clinical_result['confidence'])}."
            )
        )


    if clinical_features:

        important_names = [
            item[
                "display_name"
            ]
            for item in clinical_features[
                :3
            ]
        ]


        explanation_parts.append(
            (
                "The strongest patient-level clinical "
                "model-behavior signals include "
                +
                ", ".join(
                    important_names
                )
                +
                "."
            )
        )


    if mri_result[
        "status"
    ] == "OK":

        explanation_parts.append(
            (
                f"The MRI Agent independently predicts "
                f"{mri_result['prediction']} "
                f"with reported probability "
                f"{probability_percent(mri_result['confidence'])}."
            )
        )


    if mri_features:

        important_names = [
            item[
                "display_name"
            ]
            for item in mri_features
        ]


        explanation_parts.append(
            (
                "Important MRI model-behavior features include "
                +
                ", ".join(
                    important_names
                )
                +
                "."
            )
        )


    agreement_status = decision_result[
        "agreement_status"
    ]


    # =========================================================================
    # REVIEW POLICY EXPLANATION
    # =========================================================================

    if (
        agreement_status
        ==
        "AGREEMENT_HIGH_CONFIDENCE"
    ):

        explanation_parts.append(
            (
                "MRI and clinical predictions agree, and "
                "clinical confidence meets the frozen review "
                "threshold. Automatic acceptance is permitted "
                "by the validation-selected policy."
            )
        )


    elif (
        agreement_status
        ==
        "AGREEMENT_LOW_CONFIDENCE"
    ):

        explanation_parts.append(
            (
                "MRI and clinical predictions agree, but "
                "clinical confidence is below the frozen "
                "review threshold. The prediction is retained "
                "but the case is flagged for review."
            )
        )


    elif (
        agreement_status
        ==
        "DISAGREEMENT_REVIEW"
    ):

        explanation_parts.append(
            (
                "MRI and clinical predictions disagree. "
                "The Clinical Agent remains the primary "
                "validated decision branch, and the case "
                "is flagged for review."
            )
        )


    elif (
        agreement_status
        ==
        "CLINICAL_ONLY_REVIEW"
    ):

        explanation_parts.append(
            (
                "MRI evidence is unavailable. "
                "The clinical prediction is retained, but "
                "the incomplete multimodal case requires review."
            )
        )


    elif (
        agreement_status
        ==
        "MRI_ONLY_REVIEW"
    ):

        explanation_parts.append(
            (
                "Clinical evidence is unavailable. "
                "The MRI result is presented only as supporting "
                "structural evidence and requires review."
            )
        )


    elif (
        agreement_status
        ==
        "NO_DATA"
    ):

        explanation_parts.append(
            (
                "No usable multimodal evidence is available."
            )
        )


    combined_explanation = " ".join(
        explanation_parts
    )


    return {

        "status":
            "OK",

        "method":
            (
                "Model-agnostic patient-level feature perturbation "
                "using TRAIN-derived reference values"
            ),

        "review_policy":
            {

                "clinical_confidence_threshold":
                    CLINICAL_REVIEW_THRESHOLD,

                "policy_source":
                    "Frozen VALIDATION-selected threshold",

                "review_required":
                    decision_result[
                        "review_required"
                    ],
            },

        "mri_explanation":
            {

                "prediction":
                    (
                        mri_xai.get(
                            "prediction"
                        )
                        if mri_xai
                        else None
                    ),

                "prediction_probability":
                    (
                        mri_xai.get(
                            "prediction_probability"
                        )
                        if mri_xai
                        else None
                    ),

                "important_features":
                    mri_features,
            },

        "clinical_explanation":
            {

                "prediction":
                    (
                        clinical_xai.get(
                            "prediction"
                        )
                        if clinical_xai
                        else None
                    ),

                "prediction_probability":
                    (
                        clinical_xai.get(
                            "prediction_probability"
                        )
                        if clinical_xai
                        else None
                    ),

                "important_features":
                    clinical_features,
            },

        "cross_modal_agreement":
            (
                mri_result[
                    "prediction"
                ]
                ==
                clinical_result[
                    "prediction"
                ]
            ),

        "combined_explanation":
            combined_explanation,

        "method_warning":
            (
                "Feature effects describe how the trained "
                "models respond to feature perturbations. "
                "They do not establish causal medical relationships."
            ),
    }


# =============================================================================
# BUILD PATIENT REPORT
# =============================================================================

def build_patient_report(
    ptid,
):

    mri_result = run_mri_agent(
        ptid
    )


    clinical_result = run_clinical_agent(
        ptid
    )


    decision_result = run_decision_agent(
        mri_result,
        clinical_result,
    )


    explainability_result = run_explainability_agent(
        ptid,
        mri_result,
        clinical_result,
        decision_result,
    )


    true_diagnosis = None


    patient_clinical = clinical_df[
        clinical_df[
            "PTID"
        ]
        ==
        ptid
    ]


    if len(
        patient_clinical
    ) > 0:

        true_diagnosis = safe_value(
            patient_clinical.iloc[
                0
            ][
                "DIAGNOSIS"
            ]
        )


    report = {

        "system":
            "NeuroGuard AI",

        "prototype_type":
            (
                "Explainable multimodal multi-agent "
                "dementia decision-support prototype"
            ),

        "ptid":
            ptid,

        "reference_diagnosis":
            true_diagnosis,

        "frozen_review_policy":
            {

                "clinical_confidence_threshold":
                    CLINICAL_REVIEW_THRESHOLD,

                "selected_using":
                    "VALIDATION split only",

                "test_tuning_allowed":
                    False,
            },

        "mri_agent":
            mri_result,

        "clinical_agent":
            clinical_result,

        "decision_agent":
            decision_result,

        "explainability_agent":
            explainability_result,

        "disclaimer":
            (
                "Research prototype only. "
                "Model explanations describe model behavior "
                "rather than causal medical relationships. "
                "Not intended to replace assessment by qualified "
                "healthcare professionals."
            ),
    }


    return report


# =============================================================================
# SAVE REPORT
# =============================================================================

def save_report(
    report,
):

    ptid = report[
        "ptid"
    ]


    output_path = (
        REPORT_DIR
        /
        f"{ptid}_neuroguard_report.json"
    )


    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
        )


    return output_path


# =============================================================================
# PRINT FEATURE EFFECT
# =============================================================================

def print_feature_effect(
    item,
):

    print(
        "  -",
        item[
            "display_name"
        ]
    )


    print(
        "      Patient value:",
        item[
            "patient_value"
        ]
    )


    print(
        "      Reference value:",
        item[
            "reference_value"
        ]
    )


    print(
        "      Effect:",
        f"{item['probability_effect']:+.4f}"
    )


    print(
        "      Direction:",
        item[
            "effect_direction"
        ]
    )


# =============================================================================
# PRINT REPORT
# =============================================================================

def print_report(
    report,
):

    heading(
        "NEUROGUARD AI PATIENT REPORT"
    )


    print(
        "PTID:",
        report[
            "ptid"
        ]
    )


    print(
        "Reference diagnosis:",
        report[
            "reference_diagnosis"
        ]
    )


    print(
        "Frozen review threshold:",
        f"{CLINICAL_REVIEW_THRESHOLD:.2f}"
    )


    print()


    # =========================================================================
    # MRI AGENT
    # =========================================================================

    print(
        "MRI AGENT"
    )


    print(
        "-" * 100
    )


    mri = report[
        "mri_agent"
    ]


    print(
        "Status:",
        mri[
            "status"
        ]
    )


    if mri[
        "status"
    ] == "OK":

        print(
            "Prediction:",
            mri[
                "prediction"
            ]
        )


        print(
            "Confidence:",
            f"{mri['confidence']:.4f}"
        )


        print(
            "Probabilities:"
        )


        for label in CLASS_ORDER:

            marker = (
                " <-- selected"
                if label
                ==
                mri[
                    "prediction"
                ]
                else ""
            )


            print(
                f"  {label}: "
                f"{mri['probabilities'][label]:.4f}"
                f"{marker}"
            )


        print(
            "MRI QC:",
            mri[
                "evidence"
            ][
                "mri_qc"
            ]
        )


        print(
            "Left hippocampal volume:",
            mri[
                "evidence"
            ][
                "left_total_volume"
            ]
        )


        print(
            "Right hippocampal volume:",
            mri[
                "evidence"
            ][
                "right_total_volume"
            ]
        )


        print(
            "Bilateral hippocampal volume:",
            mri[
                "evidence"
            ][
                "bilateral_hippocampus_volume"
            ]
        )


        print(
            "Hippocampal asymmetry:",
            mri[
                "evidence"
            ][
                "hippocampus_asymmetry"
            ]
        )


    print()


    # =========================================================================
    # CLINICAL AGENT
    # =========================================================================

    print(
        "CLINICAL AGENT"
    )


    print(
        "-" * 100
    )


    clinical = report[
        "clinical_agent"
    ]


    print(
        "Status:",
        clinical[
            "status"
        ]
    )


    if clinical[
        "status"
    ] == "OK":

        print(
            "Prediction:",
            clinical[
                "prediction"
            ]
        )


        print(
            "Confidence:",
            f"{clinical['confidence']:.4f}"
        )


        print(
            "Probabilities:"
        )


        for label in CLASS_ORDER:

            marker = (
                " <-- selected"
                if label
                ==
                clinical[
                    "prediction"
                ]
                else ""
            )


            print(
                f"  {label}: "
                f"{clinical['probabilities'][label]:.4f}"
                f"{marker}"
            )


        print(
            "MMSE:",
            clinical[
                "evidence"
            ][
                "MMSCORE"
            ]
        )


        print(
            "CDR:",
            clinical[
                "evidence"
            ][
                "CDGLOBAL"
            ]
        )


        print(
            "CDR-SB:",
            clinical[
                "evidence"
            ][
                "CDRSB"
            ]
        )


        print(
            "APOE genotype:",
            clinical[
                "evidence"
            ][
                "GENOTYPE"
            ]
        )


        print(
            "Clinical visit:",
            clinical[
                "evidence"
            ][
                "visit"
            ]
        )


        print(
            "Visit selection:",
            clinical[
                "evidence"
            ][
                "visit_selection"
            ]
        )


    print()


    # =========================================================================
    # DECISION AGENT
    # =========================================================================

    print(
        "DECISION AGENT"
    )


    print(
        "-" * 100
    )


    decision = report[
        "decision_agent"
    ]


    print(
        "Final prediction:",
        decision[
            "final_prediction"
        ]
    )


    if decision[
        "confidence"
    ] is not None:

        print(
            "Confidence:",
            f"{decision['confidence']:.4f}"
        )


    print(
        "Policy status:",
        decision[
            "agreement_status"
        ]
    )


    print(
        "Review required:",
        decision[
            "review_required"
        ]
    )


    print(
        "Review threshold:",
        decision[
            "review_threshold"
        ]
    )


    print(
        "Reason:"
    )


    print(
        decision[
            "decision_basis"
        ]
    )


    print()


    # =========================================================================
    # EXPLAINABILITY AGENT
    # =========================================================================

    print(
        "EXPLAINABILITY AGENT"
    )


    print(
        "-" * 100
    )


    xai = report[
        "explainability_agent"
    ]


    print(
        "Status:",
        xai[
            "status"
        ]
    )


    if xai[
        "status"
    ] == "OK":

        print()


        print(
            "Important Clinical Features:"
        )


        clinical_features = xai[
            "clinical_explanation"
        ][
            "important_features"
        ]


        if clinical_features:

            for item in clinical_features:

                print_feature_effect(
                    item
                )

        else:

            print(
                "  No clinical feature effects available."
            )


        print()


        print(
            "Important MRI Features:"
        )


        mri_features = xai[
            "mri_explanation"
        ][
            "important_features"
        ]


        if mri_features:

            for item in mri_features:

                print_feature_effect(
                    item
                )

        else:

            print(
                "  No MRI feature effects available."
            )


        print()


        print(
            "Combined explanation:"
        )


        print(
            xai[
                "combined_explanation"
            ]
        )


        print()


        print(
            "XAI warning:"
        )


        print(
            xai[
                "method_warning"
            ]
        )


    else:

        print(
            xai[
                "combined_explanation"
            ]
        )


    print()


    print(
        "DISCLAIMER:"
    )


    print(
        report[
            "disclaimer"
        ]
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    heading(
        "NEUROGUARD AI EXPLAINABLE MULTI-AGENT PIPELINE"
    )


    # =========================================================================
    # GET PTID
    # =========================================================================

    if len(
        sys.argv
    ) >= 2:

        ptid = sys.argv[
            1
        ]

    else:

        ptid = common_ptids[
            0
        ]


        print(
            "No PTID provided."
        )


        print(
            "Using default demo patient:",
            ptid
        )


    # =========================================================================
    # VALIDATE PTID
    # =========================================================================

    if ptid not in common_ptids:

        print()


        print(
            f"ERROR: {ptid} is not available "
            "in both MRI and clinical datasets."
        )


        print()


        print(
            "Example available PTIDs:"
        )


        for value in common_ptids[
            :10
        ]:

            print(
                value
            )


        return


    # =========================================================================
    # RUN FULL SYSTEM
    # =========================================================================

    report = build_patient_report(
        ptid
    )


    # =========================================================================
    # DISPLAY
    # =========================================================================

    print_report(
        report
    )


    # =========================================================================
    # SAVE
    # =========================================================================

    output_path = save_report(
        report
    )


    heading(
        "REPORT SAVED"
    )


    print(
        output_path
    )


    print()


    print(
        "NeuroGuard AI explainable multi-agent inference complete!"
    )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":

    main()