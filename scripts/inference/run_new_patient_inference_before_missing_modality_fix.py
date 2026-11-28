"""
run_new_patient_inference.py

NEUROGUARD AI - NEW PATIENT INFERENCE PIPELINE
==============================================

Purpose
-------
Run NeuroGuard on a NEW patient who is not already present in the
384-patient ADNI aligned dataset.

This stage accepts:

1. A raw NIfTI MRI (.nii/.nii.gz) OR eight extracted hippocampal MRI features
2. Clinical/tabular features
3. Genetic and medical-history features
4. Optional free-text clinical note
5. Local RAG medical-literature retrieval

IMPORTANT
---------
Raw NIfTI MRI input is connected to the existing frozen deterministic
ADNI -> MNI -> hippocampus pipeline through
extract_new_patient_mri_features.py. The generated eight features are
then passed to the same frozen MRI classifier.

Pre-extracted feature JSON input remains supported for reproducibility
and faster repeated inference.

No model is retrained.

Research decision-support prototype only.
"""

from pathlib import Path
import argparse
import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AGENT_DIR = (
    PROJECT_ROOT
    / "scripts"
    / "agents"
)

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(AGENT_DIR),
    )

EXPLAINABILITY_DIR = (
    PROJECT_ROOT
    / "scripts"
    / "explainability"
)

if str(EXPLAINABILITY_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(EXPLAINABILITY_DIR),
    )


# =============================================================================
# IMPORT SUPPORTING AGENTS
# =============================================================================

from genetic_risk_agent import (
    APOE_RISK_WEIGHTS,
    FAMILY_HISTORY_WEIGHTS,
    MEDICAL_HISTORY_WEIGHTS,
    normalize_binary,
    normalize_genotype,
    classify_risk_score,
)

from clinical_nlp_agent import (
    run_clinical_nlp_agent,
)

from medical_rag_agent import (
    run_medical_rag_agent,
)

from new_patient_explainability import (
    explain_new_patient,
    explain_new_patient_mri,
    save_new_patient_explanation,
)

from generate_3d_gradcam import (
    run_gradcam,
)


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
# RAW MRI FEATURE EXTRACTION ADAPTER
# =============================================================================

RAW_MRI_EXTRACTOR_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "inference"
    / "extract_new_patient_mri_features.py"
)

RAW_MRI_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "new_patient_mri"
)


# =============================================================================
# OUTPUT
# =============================================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "new_patient_inference"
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

# Frozen using VALIDATION only.
CLINICAL_REVIEW_THRESHOLD = 0.50


# =============================================================================
# LOAD FROZEN MODELS
# =============================================================================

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


# Core cognitive/functional measurements that justify running the
# diagnostic Clinical Agent. Demographics, APOE and medical/family-history
# fields alone must not trigger a clinical diagnosis.
CLINICAL_EVIDENCE_FEATURES = [
    feature
    for feature in [
        "MMSCORE",
        "CDGLOBAL",
        "CDRSB",
        "FAQTOTAL",
        "ADAS_TOTSCORE",
        "ADAS13",
    ]
    if feature in CLINICAL_FEATURES
]


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):
    print()
    print("=" * 110)
    print(text)
    print("=" * 110)


def safe_value(value):

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    if isinstance(
        value,
        np.generic,
    ):
        return value.item()

    return value



def is_missing(value):
    """Safely detect None, pandas.NA, NaN, and similar missing values."""
    if value is None:
        return True

    try:
        result = pd.isna(value)

        if isinstance(result, (bool, np.bool_)):
            return bool(result)

    except Exception:
        pass

    return False


def clinical_evidence_available(clinical_input):
    """
    Return True only when at least one core cognitive/functional clinical
    measurement was actually supplied by the user.

    This prevents a completely empty clinical assessment from being converted
    into an artificial prediction by the frozen model's imputers.
    """
    for feature in CLINICAL_EVIDENCE_FEATURES:
        value = clinical_input.get(feature)

        if is_missing(value):
            continue

        if isinstance(value, str) and value.strip() == "":
            continue

        return True

    return False


def build_safe_clinical_input_report(clinical_input):
    """Return all frozen clinical-model inputs in JSON-safe form."""
    output = {}

    for feature in CLINICAL_FEATURES:
        value = clinical_input.get(feature)

        if is_missing(value):
            output[feature] = None
        elif isinstance(value, str) and value.strip() == "":
            output[feature] = None
        else:
            output[feature] = safe_value(value)

    return output


def safe_binary(value):
    """Normalize binary risk values without ever evaluating pandas.NA as bool."""
    normalized = normalize_binary(value)

    if is_missing(normalized):
        return None

    try:
        return int(float(normalized))
    except (TypeError, ValueError):
        return None


def align_probabilities(
    probability_array,
    classes,
):

    classes = list(
        classes
    )

    output = {}

    for label in CLASS_ORDER:

        if label not in classes:
            raise RuntimeError(
                f"Missing class {label}. "
                f"Model classes={classes}"
            )

        index = classes.index(
            label
        )

        output[
            label
        ] = float(
            probability_array[
                index
            ]
        )

    return output


def load_json(path):

    path = Path(
        path
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Input JSON not found:\n{path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def validate_required_fields(
    data,
    required_fields,
    name,
):

    missing = [
        field
        for field
        in required_fields
        if field not in data
    ]

    if missing:

        raise ValueError(
            f"{name} is missing required fields:\n"
            +
            "\n".join(
                f"  - {field}"
                for field
                in missing
            )
        )


# =============================================================================
# RAW MRI -> FROZEN MRI FEATURES
# =============================================================================

def sanitize_patient_id(patient_id):
    return (
        str(patient_id)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
    )


def extract_mri_features_from_raw_nifti(
    patient_id,
    mri_path,
):
    """Run the already-validated frozen MRI preprocessing/segmentation pipeline.

    The extractor performs deterministic ADNI->MNI registration, hippocampal ROI
    extraction, MONAI preprocessing, frozen U-Net segmentation, atlas-aware
    postprocessing, spatial QC, and extraction of the exact eight features used
    by the frozen MRI classifier. No model is retrained.
    """

    mri_path = Path(mri_path).expanduser().resolve()

    if not mri_path.exists():
        raise FileNotFoundError(
            f"Raw MRI file not found:\n{mri_path}"
        )

    if not RAW_MRI_EXTRACTOR_PATH.exists():
        raise FileNotFoundError(
            "Raw MRI extractor not found:\n"
            f"{RAW_MRI_EXTRACTOR_PATH}"
        )

    lower_name = mri_path.name.lower()
    if not (
        lower_name.endswith(".nii")
        or lower_name.endswith(".nii.gz")
    ):
        raise ValueError(
            "--mri must point to a NIfTI file ending in .nii or .nii.gz"
        )

    command = [
        sys.executable,
        str(RAW_MRI_EXTRACTOR_PATH),
        "--patient-id",
        str(patient_id),
        "--mri",
        str(mri_path),
    ]

    heading("RAW MRI -> FROZEN HIPPOCAMPAL FEATURE EXTRACTION")
    print("Running:")
    print(" ".join(f'\"{item}\"' if " " in item else item for item in command))
    print()

    completed = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        check=False,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "Raw MRI feature extraction failed with exit code "
            f"{completed.returncode}. See the extractor output above."
        )

    safe_id = sanitize_patient_id(patient_id)
    feature_path = (
        RAW_MRI_OUTPUT_ROOT
        / safe_id
        / f"{safe_id}_mri_features.json"
    )

    if not feature_path.exists():
        raise FileNotFoundError(
            "The raw MRI extractor completed, but the expected feature JSON "
            "was not found:\n"
            f"{feature_path}"
        )

    features = load_json(feature_path)
    validate_required_fields(
        features,
        MRI_FEATURES,
        "Extracted MRI feature output",
    )

    return features, feature_path


# =============================================================================
# MRI AGENT - NEW PATIENT
# =============================================================================

def run_new_patient_mri_agent(
    mri_features,
):

    validate_required_fields(
        mri_features,
        MRI_FEATURES,
        "MRI feature input",
    )

    values = {}

    for feature in MRI_FEATURES:

        value = mri_features[
            feature
        ]

        if value is None:
            raise ValueError(
                f"MRI feature {feature} is missing."
            )

        values[
            feature
        ] = float(
            value
        )

    X = pd.DataFrame(
        [
            values
        ],
        columns=MRI_FEATURES,
        dtype=float,
    )

    prediction = str(
        mri_model.predict(
            X.values
        )[0]
    )

    probability_array = (
        mri_model.predict_proba(
            X.values
        )[0]
    )

    probabilities = align_probabilities(
        probability_array,
        mri_model.classes_,
    )

    confidence = float(
        probabilities[
            prediction
        ]
    )

    return {
        "status":
            "OK",

        "prediction":
            prediction,

        "confidence":
            confidence,

        "probabilities":
            probabilities,

        "features":
            {
                feature:
                    float(
                        values[
                            feature
                        ]
                    )
                for feature
                in MRI_FEATURES
            },
    }


# =============================================================================
# CLINICAL AGENT - NEW PATIENT
# =============================================================================

def run_new_patient_clinical_agent(
    clinical_input,
):

    # =========================================================================
    # VALIDATE REQUIRED FEATURE NAMES
    # =========================================================================

    validate_required_fields(
        clinical_input,
        CLINICAL_FEATURES,
        "Clinical input",
    )


    # =========================================================================
    # CLINICAL MODALITY AVAILABILITY GATE
    # =========================================================================
    #
    # The frozen sklearn pipeline contains imputers so that occasional missing
    # values inside a genuine clinical assessment can be handled. Those
    # imputers must NOT be used to manufacture a diagnosis when the user has
    # supplied no cognitive/functional clinical measurements at all.
    # =========================================================================

    if not clinical_evidence_available(clinical_input):

        return {
            "status":
                "NOT_AVAILABLE",

            "prediction":
                None,

            "confidence":
                None,

            "probabilities":
                {},

            "input_features":
                build_safe_clinical_input_report(
                    clinical_input
                ),

            "available_evidence_features":
                [],

            "reason":
                (
                    "Clinical Agent was not run because no core "
                    "cognitive/functional assessment values were supplied."
                ),
        }


    # =========================================================================
    # BUILD CLEAN PATIENT INPUT
    # =========================================================================
    #
    # IMPORTANT:
    # The frozen sklearn Clinical Agent must NOT receive pandas.NA.
    #
    # Missing numeric values -> np.nan
    # Missing categorical values -> np.nan
    # Present numeric values -> float
    # Present categorical values -> normal Python strings
    #
    # This prevents:
    #
    # TypeError: boolean value of NA is ambiguous
    #
    # inside sklearn SimpleImputer.
    # =========================================================================

    patient_values = {}

    for feature in CLINICAL_FEATURES:

        value = clinical_input.get(
            feature
        )

        # =====================================================================
        # NUMERIC FEATURE
        # =====================================================================

        if feature in CLINICAL_NUMERIC_FEATURES:

            if is_missing(
                value
            ):

                patient_values[
                    feature
                ] = np.nan

            else:

                try:

                    patient_values[
                        feature
                    ] = float(
                        value
                    )

                except (
                    TypeError,
                    ValueError,
                ):

                    patient_values[
                        feature
                    ] = np.nan

        # =====================================================================
        # CATEGORICAL FEATURE
        # =====================================================================

        else:

            if is_missing(
                value
            ):

                patient_values[
                    feature
                ] = np.nan

            else:

                cleaned_value = str(
                    value
                ).strip()

                if cleaned_value == "":

                    patient_values[
                        feature
                    ] = np.nan

                else:

                    patient_values[
                        feature
                    ] = cleaned_value


    # =========================================================================
    # CREATE ONE-PATIENT DATAFRAME
    # =========================================================================

    X = pd.DataFrame(
        [
            patient_values
        ],
        columns=CLINICAL_FEATURES,
    )


    # =========================================================================
    # FORCE NUMERIC FEATURES TO FLOAT
    # =========================================================================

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


    # =========================================================================
    # FORCE CATEGORICAL FEATURES TO OBJECT + np.nan
    # =========================================================================
    #
    # Do NOT use .astype("string") here.
    # Pandas StringDtype represents missing values as pd.NA, while the
    # frozen sklearn SimpleImputer expects normal object strings + np.nan.
    # =========================================================================

    for feature in CLINICAL_CATEGORICAL_FEATURES:

        cleaned_values = []

        for value in X[
            feature
        ].tolist():

            if is_missing(
                value
            ):

                cleaned_values.append(
                    np.nan
                )

            else:

                cleaned_value = str(
                    value
                ).strip()

                if cleaned_value == "":

                    cleaned_values.append(
                        np.nan
                    )

                else:

                    cleaned_values.append(
                        cleaned_value
                    )

        X[
            feature
        ] = pd.Series(
            cleaned_values,
            index=X.index,
            dtype=object,
        )


    # =========================================================================
    # FINAL SAFETY PASS
    # =========================================================================

    X = X.replace(
        {
            pd.NA: np.nan,
        }
    )


    # =========================================================================
    # DEBUG INFORMATION
    # =========================================================================

    print()
    print("=" * 100)
    print("CLINICAL AGENT INPUT")
    print("=" * 100)

    for feature in CLINICAL_FEATURES:

        value = X.iloc[
            0
        ][
            feature
        ]

        print(
            f"{feature}: "
            f"{value!r} "
            f"[{type(value).__name__}]"
        )

    print()

    print(
        "Clinical DataFrame dtypes:"
    )

    print(
        X.dtypes
    )

    print("=" * 100)
    print()


    # =========================================================================
    # RUN FROZEN CLINICAL MODEL
    # =========================================================================

    prediction_array = (
        clinical_model.predict(
            X
        )
    )

    prediction = str(
        prediction_array[
            0
        ]
    )


    # =========================================================================
    # PREDICT PROBABILITIES
    # =========================================================================

    probability_array = (
        clinical_model.predict_proba(
            X
        )[
            0
        ]
    )

    probabilities = align_probabilities(
        probability_array,
        clinical_model.classes_,
    )

    confidence = float(
        probabilities[
            prediction
        ]
    )


    # =========================================================================
    # BUILD SAFE INPUT REPORT
    # =========================================================================

    input_features = {}

    for feature in CLINICAL_FEATURES:

        original_value = (
            clinical_input.get(
                feature
            )
        )

        if is_missing(
            original_value
        ):

            input_features[
                feature
            ] = None

        else:

            input_features[
                feature
            ] = safe_value(
                original_value
            )


    # =========================================================================
    # RETURN CLINICAL AGENT RESULT
    # =========================================================================

    return {
        "status":
            "OK",

        "prediction":
            prediction,

        "confidence":
            confidence,

        "probabilities":
            probabilities,

        "input_features":
            input_features,

        "available_evidence_features":
            [
                feature
                for feature
                in CLINICAL_EVIDENCE_FEATURES
                if not is_missing(
                    clinical_input.get(
                        feature
                    )
                )
                and not (
                    isinstance(
                        clinical_input.get(
                            feature
                        ),
                        str,
                    )
                    and clinical_input.get(
                        feature
                    ).strip() == ""
                )
            ],
    }


# =============================================================================
# GENETIC / RISK AGENT - NEW PATIENT
# =============================================================================

def run_new_patient_genetic_risk_agent(
    clinical_input,
):

    genotype = normalize_genotype(
        clinical_input.get(
            "GENOTYPE"
        )
    )

    # Prevent: TypeError: boolean value of NA is ambiguous
    if is_missing(genotype):
        genotype = None

    apoe_score = APOE_RISK_WEIGHTS.get(
        genotype,
        0.0,
    )

    family_score = 0.0
    medical_score = 0.0

    family_findings = {}
    medical_findings = {}

    flags = []


    # =========================================================================
    # APOE
    # =========================================================================

    if not is_missing(genotype):

        alleles = str(genotype).split(
            "/"
        )

        if genotype == "4/4":

            flags.append(
                "APOE_E4_HOMOZYGOUS"
            )

        elif "4" in alleles:

            flags.append(
                "APOE_E4_PRESENT"
            )


    # =========================================================================
    # FAMILY HISTORY
    # =========================================================================

    for feature, weight in FAMILY_HISTORY_WEIGHTS.items():

        value = safe_binary(
            clinical_input.get(
                feature
            )
        )

        positive = (
            value == 1
            if value is not None
            else False
        )

        if positive:
            family_score += weight

        family_findings[
            feature
        ] = {
            "value":
                safe_value(
                    clinical_input.get(
                        feature
                    )
                ),

            "positive":
                (
                    bool(
                        positive
                    )
                    if value is not None
                    else None
                ),
        }


    if any(
        item[
            "positive"
        ]
        for item
        in family_findings.values()
        if item[
            "positive"
        ] is not None
    ):

        flags.append(
            "POSITIVE_FAMILY_HISTORY"
        )


    # =========================================================================
    # MEDICAL HISTORY
    # =========================================================================

    medical_flag_names = {
        "MH4CARD":
            "CARDIOVASCULAR_HISTORY",

        "MH9ENDO":
            "ENDOCRINE_METABOLIC_HISTORY",

        "MH2NEURL":
            "NEUROLOGICAL_HISTORY",

        "MH3HEAD":
            "HEAD_INJURY_HISTORY",

        "MHPSYCH":
            "PSYCHIATRIC_HISTORY",
    }


    for feature, weight in MEDICAL_HISTORY_WEIGHTS.items():

        value = safe_binary(
            clinical_input.get(
                feature
            )
        )

        positive = (
            value == 1
            if value is not None
            else False
        )

        if positive:

            medical_score += weight

            if feature in medical_flag_names:
                flags.append(
                    medical_flag_names[
                        feature
                    ]
                )

        medical_findings[
            feature
        ] = {
            "value":
                safe_value(
                    clinical_input.get(
                        feature
                    )
                ),

            "positive":
                (
                    bool(
                        positive
                    )
                    if value is not None
                    else None
                ),
        }


    total_score = float(
        apoe_score
        +
        family_score
        +
        medical_score
    )


    risk_level = classify_risk_score(
        total_score
    )


    return {
        "status":
            "OK",

        "genotype":
            genotype,

        "score_components":
            {
                "apoe":
                    float(
                        apoe_score
                    ),

                "family_history":
                    float(
                        family_score
                    ),

                "medical_history":
                    float(
                        medical_score
                    ),
            },

        "risk_score":
            total_score,

        "risk_level":
            risk_level,

        "risk_flags":
            flags,

        "family_history":
            family_findings,

        "medical_history":
            medical_findings,

        "warning":
            (
                "This is an interpretable heuristic risk-evidence "
                "summary and not a diagnostic probability."
            ),
    }


# =============================================================================
# DECISION AGENT
# =============================================================================

def run_new_patient_decision_agent(
    mri_result,
    clinical_result,
):

    mri_prediction = mri_result[
        "prediction"
    ]

    # =========================================================================
    # CLINICAL MODALITY UNAVAILABLE
    # =========================================================================

    if (
        clinical_result.get(
            "status"
        )
        !=
        "OK"
    ):

        return {
            "final_prediction":
                mri_prediction,

            "confidence":
                float(
                    mri_result[
                        "confidence"
                    ]
                ),

            "policy_status":
                "MRI_ONLY_CLINICAL_UNAVAILABLE",

            "review_required":
                True,

            "review_threshold":
                CLINICAL_REVIEW_THRESHOLD,

            "reason":
                (
                    "No usable cognitive/functional clinical assessment "
                    "was supplied, so the Clinical Agent was not run. "
                    f"The available MRI Agent predicts {mri_prediction}. "
                    "Because this is an MRI-only decision, manual review "
                    "is required."
                ),
        }


    clinical_prediction = clinical_result[
        "prediction"
    ]

    clinical_confidence = float(
        clinical_result[
            "confidence"
        ]
    )

    agree = (
        mri_prediction
        ==
        clinical_prediction
    )


    # =========================================================================
    # AGREEMENT
    # =========================================================================

    if agree:

        if (
            clinical_confidence
            >=
            CLINICAL_REVIEW_THRESHOLD
        ):

            return {
                "final_prediction":
                    clinical_prediction,

                "confidence":
                    clinical_confidence,

                "policy_status":
                    "AGREEMENT_HIGH_CONFIDENCE",

                "review_required":
                    False,

                "review_threshold":
                    CLINICAL_REVIEW_THRESHOLD,

                "reason":
                    (
                        f"MRI and Clinical Agents both predict "
                        f"{clinical_prediction}. Clinical confidence "
                        f"{clinical_confidence:.4f} meets the frozen "
                        f"validation-selected threshold "
                        f"{CLINICAL_REVIEW_THRESHOLD:.2f}."
                    ),
            }


        return {
            "final_prediction":
                clinical_prediction,

            "confidence":
                clinical_confidence,

            "policy_status":
                "AGREEMENT_LOW_CONFIDENCE",

            "review_required":
                True,

            "review_threshold":
                CLINICAL_REVIEW_THRESHOLD,

            "reason":
                (
                    f"MRI and Clinical Agents both predict "
                    f"{clinical_prediction}, but Clinical confidence "
                    f"{clinical_confidence:.4f} is below the frozen "
                    f"threshold {CLINICAL_REVIEW_THRESHOLD:.2f}."
                ),
        }


    # =========================================================================
    # DISAGREEMENT
    # =========================================================================

    return {
        "final_prediction":
            clinical_prediction,

        "confidence":
            clinical_confidence,

        "policy_status":
            "DISAGREEMENT_REVIEW",

        "review_required":
            True,

        "review_threshold":
            CLINICAL_REVIEW_THRESHOLD,

        "reason":
            (
                f"Clinical Agent predicts {clinical_prediction} "
                f"while MRI Agent predicts {mri_prediction}. "
                "The Clinical Agent remains the primary validated "
                "branch and the disagreement requires review."
            ),
    }


# =============================================================================
# BUILD RAG QUERY
# =============================================================================

def build_rag_query(
    mri_result,
    clinical_result,
    genetic_result,
    nlp_result,
):

    clinical_features = clinical_result.get(
        "input_features",
        {},
    )

    mri_features = mri_result[
        "features"
    ]

    parts = [
        (
            "Retrieve medical literature relevant to Alzheimer's "
            "disease, mild cognitive impairment and dementia assessment."
        )
    ]

    parts.append(
        (
            f"MRI Agent prediction is "
            f"{mri_result['prediction']}."
        )
    )

    if (
        clinical_result.get(
            "status"
        )
        ==
        "OK"
    ):
        parts.append(
            (
                f"Clinical Agent prediction is "
                f"{clinical_result['prediction']}."
            )
        )
    else:
        parts.append(
            (
                "Clinical diagnostic evidence was unavailable, so the "
                "Clinical Agent was not run."
            )
        )


    if (
        "BILATERAL_HIPPOCAMPUS_VOLUME"
        in mri_features
    ):

        parts.append(
            (
                "Relevant imaging evidence includes hippocampal "
                f"volume and atrophy. Bilateral hippocampal volume "
                f"is "
                f"{mri_features['BILATERAL_HIPPOCAMPUS_VOLUME']}."
            )
        )


    mmse = clinical_features.get(
        "MMSCORE"
    )

    cdr = clinical_features.get(
        "CDGLOBAL"
    )

    cdrsb = clinical_features.get(
        "CDRSB"
    )

    genotype = clinical_features.get(
        "GENOTYPE"
    )


    if not is_missing(mmse):
        parts.append(
            f"MMSE is {mmse}."
        )

    if not is_missing(cdr):
        parts.append(
            f"CDR is {cdr}."
        )

    if not is_missing(cdrsb):
        parts.append(
            f"CDR-SB is {cdrsb}."
        )

    if not is_missing(genotype):
        parts.append(
            (
                f"APOE genotype is "
                f"{genotype}."
            )
        )


    if genetic_result.get(
        "risk_level"
    ):

        parts.append(
            (
                "Genetic/risk evidence level is "
                f"{genetic_result['risk_level']}."
            )
        )


    if (
        nlp_result.get(
            "status"
        )
        ==
        "OK"
    ):

        categories = nlp_result.get(
            "positive_categories",
            [],
        )

        if categories:

            parts.append(
                (
                    "Clinical-note findings include "
                    +
                    ", ".join(
                        categories
                    )
                    +
                    "."
                )
            )


    parts.append(
        (
            "Retrieve evidence concerning hippocampal MRI biomarkers, "
            "APOE epsilon 4, MMSE, CDR, CDR-SB, MCI progression and "
            "multimodal dementia assessment."
        )
    )


    return " ".join(
        parts
    )


# =============================================================================
# MAIN NEW-PATIENT PIPELINE
# =============================================================================

def run_new_patient_inference(
    patient_id,
    mri_features,
    clinical_input,
    clinical_note=None,
    raw_mri_path=None,
):

    # =========================================================================
    # MRI
    # =========================================================================

    mri_result = run_new_patient_mri_agent(
        mri_features
    )


    # =========================================================================
    # CLINICAL
    # =========================================================================

    clinical_result = run_new_patient_clinical_agent(
        clinical_input
    )


    # =========================================================================
    # GENETIC
    # =========================================================================

    genetic_result = (
        run_new_patient_genetic_risk_agent(
            clinical_input
        )
    )


    # =========================================================================
    # NLP
    # =========================================================================

    nlp_result = run_clinical_nlp_agent(
        clinical_note=clinical_note,
        ptid=patient_id,
    )


    # =========================================================================
    # DECISION
    # =========================================================================

    decision_result = run_new_patient_decision_agent(
        mri_result,
        clinical_result,
    )


    # =========================================================================
    # EXPLAINABILITY
    # =========================================================================

    mri_qc = (
        mri_features.get("SUBJECT_QC")
        or mri_features.get("MRI_QC")
        or mri_features.get("subject_qc")
        or mri_features.get("mri_qc")
    )

    if (
        clinical_result.get(
            "status"
        )
        ==
        "OK"
    ):

        explainability_result = explain_new_patient(
            patient_id=patient_id,
            mri_features=mri_features,
            clinical_input=clinical_input,
            mri_prediction=mri_result["prediction"],
            clinical_prediction=clinical_result["prediction"],
            final_prediction=decision_result["final_prediction"],
            mri_qc=mri_qc,
            review_required=decision_result["review_required"],
            policy_status=decision_result["policy_status"],
        )

    else:

        mri_explanation = explain_new_patient_mri(
            mri_features=mri_features,
            expected_prediction=mri_result["prediction"],
            mri_qc=mri_qc,
        )

        explainability_result = {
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
                        "NOT_RUN",

                    "clinical_categorical":
                        "NOT_RUN",
                },

            "mri_explanation":
                mri_explanation,

            "clinical_explanation":
                {
                    "status":
                        "NOT_AVAILABLE",

                    "prediction":
                        None,

                    "reason":
                        clinical_result.get(
                            "reason"
                        ),
                },

            "cross_modal_agreement":
                None,

            "combined_explanation":
                (
                    f"The Clinical Agent was not run because no usable "
                    f"cognitive/functional clinical assessment was supplied. "
                    f"The MRI Agent predicts {mri_result['prediction']} with "
                    f"reported probability "
                    f"{100.0 * float(mri_result['confidence']):.1f}%. "
                    f"The Decision Agent therefore uses MRI evidence only and "
                    f"requires manual review. Decision policy status is "
                    f"{decision_result['policy_status']}."
                ),

            "interpretation_warning":
                (
                    "MRI feature effects describe how the trained MRI model "
                    "responds to feature perturbations. No clinical-model "
                    "explanation is generated because the Clinical Agent was "
                    "not run."
                ),
        }

    explainability_report_path = save_new_patient_explanation(
        explainability_result
    )

    explainability_result[
        "saved_report"
    ] = str(
        explainability_report_path
    )


    # =========================================================================
    # VISUAL MRI EXPLAINABILITY - 3D GRAD-CAM
    # =========================================================================

    if raw_mri_path:

        gradcam_result = run_gradcam(
            patient_id=patient_id,
            mri_path=raw_mri_path,
            target_class=None,
        )

        gradcam_status = "OK"

    else:

        gradcam_result = {
            "status":
                "NOT_AVAILABLE",

            "reason":
                (
                    "Grad-CAM requires the patient's raw structural MRI. "
                    "This inference run used pre-extracted MRI features only."
                ),

            "interpretation_warning":
                (
                    "Feature-level MRI explainability remains available, "
                    "but no image-based Grad-CAM visualization can be generated "
                    "without the original MRI volume."
                ),
        }

        gradcam_status = "NOT_AVAILABLE"


    # =========================================================================
    # RAG
    # =========================================================================

    rag_query = build_rag_query(
        mri_result,
        clinical_result,
        genetic_result,
        nlp_result,
    )


    rag_result = run_medical_rag_agent(
        query=rag_query,
        ptid=patient_id,
        top_k=5,
    )


    # =========================================================================
    # REPORT
    # =========================================================================

    return {
        "system":
            "NeuroGuard AI",

        "patient_id":
            patient_id,

        "patient_type":
            "NEW_PATIENT",

        "input_mode":
            (
                "Raw NIfTI MRI or pre-extracted hippocampal MRI features + "
                "clinical/genetic/tabular input + optional text; raw MRI runs also "
                "generate auxiliary 3D Grad-CAM visual explanations"
            ),

        "mri_agent":
            mri_result,

        "clinical_agent":
            clinical_result,

        "genetic_risk_agent":
            genetic_result,

        "clinical_nlp_agent":
            nlp_result,

        "decision_agent":
            decision_result,

        "explainability_agent":
            explainability_result,

        "gradcam_agent":
            {
                "status":
                    gradcam_status,

                "result":
                    gradcam_result,
            },

        "medical_literature_agent":
            rag_result,

        "final_result":
            {
                "prediction":
                    decision_result[
                        "final_prediction"
                    ],

                "confidence":
                    decision_result[
                        "confidence"
                    ],

                "review_required":
                    decision_result[
                        "review_required"
                    ],

                "policy_status":
                    decision_result[
                        "policy_status"
                    ],
            },

        "limitations":
            [
                (
                    "Raw MRI inference uses the frozen deterministic MNI registration, "
                    "hippocampal U-Net, atlas-aware postprocessing and eight-feature "
                    "extraction pipeline; MRI QC should still be reviewed when flagged."
                ),
                (
                    "New-patient explainability uses one-feature-at-a-time perturbation "
                    "against TRAIN-derived reference values. These effects describe "
                    "frozen model behavior and must not be interpreted as causal medical "
                    "relationships."
                ),
                (
                    "Grad-CAM visually explains the auxiliary frozen MRIResNet3D "
                    "image classifier. It does not directly explain the Gradient "
                    "Boosting MRI Agent used by the current frozen Decision Agent."
                ),
                (
                    "Genetic and NLP scores are heuristic supporting "
                    "evidence and do not override the frozen Decision Agent."
                ),
            ],

        "disclaimer":
            (
                "Research prototype only. Not intended to replace "
                "assessment by qualified healthcare professionals."
            ),
    }


# =============================================================================
# SAVE
# =============================================================================

def save_report(
    report,
):

    patient_id = report[
        "patient_id"
    ]

    safe_patient_id = (
        str(
            patient_id
        )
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


    path = (
        REPORT_DIR
        /
        f"{safe_patient_id}_new_patient_report.json"
    )


    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )


    return path


# =============================================================================
# PRINT
# =============================================================================

def print_report(
    report,
):

    heading(
        "NEUROGUARD AI - NEW PATIENT REPORT"
    )

    print(
        "Patient ID:",
        report[
            "patient_id"
        ]
    )

    print()

    print(
        "MRI AGENT"
    )

    print(
        "-" * 110
    )

    mri = report[
        "mri_agent"
    ]

    print(
        "Prediction:",
        mri[
            "prediction"
        ]
    )

    print(
        "Confidence:",
        f"{100 * mri['confidence']:.1f}%"
    )

    print()


    print(
        "CLINICAL AGENT"
    )

    print(
        "-" * 110
    )

    clinical = report[
        "clinical_agent"
    ]

    if (
        clinical.get(
            "status"
        )
        ==
        "OK"
    ):

        print(
            "Prediction:",
            clinical[
                "prediction"
            ]
        )

        print(
            "Confidence:",
            f"{100 * clinical['confidence']:.1f}%"
        )

    else:

        print(
            "Status:",
            clinical.get(
                "status",
                "NOT_AVAILABLE",
            )
        )

        print(
            "Prediction:",
            "N/A"
        )

        print(
            "Confidence:",
            "N/A"
        )

        print(
            "Reason:",
            clinical.get(
                "reason"
            )
        )

    print()


    print(
        "GENETIC / RISK AGENT"
    )

    print(
        "-" * 110
    )

    genetic = report[
        "genetic_risk_agent"
    ]

    print(
        "Risk evidence level:",
        genetic[
            "risk_level"
        ]
    )

    print(
        "Risk evidence score:",
        genetic[
            "risk_score"
        ]
    )

    print(
        "Risk flags:",
        (
            ", ".join(
                genetic[
                    "risk_flags"
                ]
            )
            if genetic[
                "risk_flags"
            ]
            else "None"
        )
    )

    print()


    print(
        "CLINICAL NLP AGENT"
    )

    print(
        "-" * 110
    )

    nlp = report[
        "clinical_nlp_agent"
    ]

    print(
        "Status:",
        nlp[
            "status"
        ]
    )

    print(
        "Evidence level:",
        nlp.get(
            "evidence_level"
        )
    )

    print(
        "Evidence score:",
        nlp.get(
            "evidence_score"
        )
    )

    print()


    print(
        "DECISION AGENT"
    )

    print(
        "-" * 110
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

    print(
        "Confidence:",
        f"{100 * decision['confidence']:.1f}%"
    )

    print(
        "Policy status:",
        decision[
            "policy_status"
        ]
    )

    print(
        "Review required:",
        decision[
            "review_required"
        ]
    )

    print(
        "Reason:"
    )

    print(
        decision[
            "reason"
        ]
    )

    print()


    print(
        "EXPLAINABILITY AGENT"
    )

    print(
        "-" * 110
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

    print()

    clinical_xai = xai.get(
        "clinical_explanation",
        {},
    )

    print(
        "Important Clinical Features:"
    )

    clinical_effects = clinical_xai.get(
        "top_feature_effects",
        [],
    )

    if clinical_effects:

        for effect in clinical_effects[:5]:

            print(
                "  -",
                effect.get(
                    "feature_label",
                    effect.get(
                        "feature"
                    ),
                )
            )

            print(
                "      Patient value:",
                effect.get(
                    "patient_value"
                )
            )

            print(
                "      Reference value:",
                effect.get(
                    "reference_value"
                )
            )

            print(
                "      Effect:",
                f"{effect.get('probability_effect', 0.0):+.4f}"
            )

            print(
                "      Direction:",
                effect.get(
                    "effect_direction"
                )
            )

    else:

        print(
            "  None"
        )

    print()

    mri_xai = xai.get(
        "mri_explanation",
        {},
    )

    print(
        "Important MRI Features:"
    )

    mri_effects = mri_xai.get(
        "top_feature_effects",
        [],
    )

    if mri_effects:

        for effect in mri_effects[:3]:

            print(
                "  -",
                effect.get(
                    "feature_label",
                    effect.get(
                        "feature"
                    ),
                )
            )

            print(
                "      Patient value:",
                effect.get(
                    "patient_value"
                )
            )

            print(
                "      Reference value:",
                effect.get(
                    "reference_value"
                )
            )

            print(
                "      Effect:",
                f"{effect.get('probability_effect', 0.0):+.4f}"
            )

            print(
                "      Direction:",
                effect.get(
                    "effect_direction"
                )
            )

    else:

        print(
            "  None"
        )

    print()

    print(
        "Combined explanation:"
    )

    print(
        xai.get(
            "combined_explanation"
        )
    )

    print()

    print(
        "XAI warning:"
    )

    print(
        xai.get(
            "interpretation_warning"
        )
    )

    print()


    print(
        "GRAD-CAM VISUAL MRI EXPLAINABILITY"
    )

    print(
        "-" * 110
    )

    gradcam_agent = report[
        "gradcam_agent"
    ]

    print(
        "Status:",
        gradcam_agent[
            "status"
        ]
    )

    gradcam_result = gradcam_agent[
        "result"
    ]

    if gradcam_agent[
        "status"
    ] == "OK":

        gradcam_prediction = gradcam_result.get(
            "prediction",
            {}
        )

        print(
            "Auxiliary ResNet prediction:",
            gradcam_prediction.get(
                "class"
            )
        )

        gradcam_confidence = gradcam_prediction.get(
            "confidence"
        )

        if gradcam_confidence is not None:

            print(
                "Auxiliary ResNet confidence:",
                f"{100 * float(gradcam_confidence):.1f}%"
            )

        gradcam_info = gradcam_result.get(
            "gradcam",
            {}
        )

        print(
            "Grad-CAM target class:",
            gradcam_info.get(
                "target_class"
            )
        )

        outputs = gradcam_result.get(
            "outputs",
            {}
        )

        print(
            "Axial heatmap:",
            outputs.get(
                "axial_overlay"
            )
        )

        print(
            "Coronal heatmap:",
            outputs.get(
                "coronal_overlay"
            )
        )

        print(
            "Sagittal heatmap:",
            outputs.get(
                "sagittal_overlay"
            )
        )

        print(
            "3D Grad-CAM volume:",
            outputs.get(
                "gradcam_nifti"
            )
        )

        print()

        print(
            "Interpretation:"
        )

        print(
            "The highlighted MRI regions are the regions that most "
            "influenced the auxiliary 3D ResNet score for the selected "
            "Grad-CAM target class."
        )

        print()

        print(
            "Grad-CAM warning:"
        )

        print(
            gradcam_result.get(
                "interpretation_warning"
            )
        )

    else:

        print(
            "Reason:",
            gradcam_result.get(
                "reason"
            )
        )

    print()


    print(
        "MEDICAL LITERATURE RAG AGENT"
    )

    print(
        "-" * 110
    )

    rag = report[
        "medical_literature_agent"
    ]

    print(
        "Status:",
        rag[
            "status"
        ]
    )

    print(
        "Evidence retrieved:",
        rag[
            "retrieval_count"
        ]
    )

    print()

    for evidence in rag[
        "retrieved_evidence"
    ]:

        print(
            f"[{evidence['rank']}] "
            f"{evidence['title']}"
        )

        print(
            "    Similarity:",
            f"{evidence['similarity']:.4f}"
        )

        print(
            "    Citation:",
            evidence[
                "citation"
            ]
        )

    print()

    print(
        "DISCLAIMER"
    )

    print(
        "-" * 110
    )

    print(
        report[
            "disclaimer"
        ]
    )


# =============================================================================
# CREATE EXAMPLE INPUT FILES
# =============================================================================

def create_example_inputs():

    example_dir = (
        PROJECT_ROOT
        / "data"
        / "new_patient_examples"
    )

    example_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    mri_example = {
        "LEFT_ANTERIOR_VOLUME": 995.0,
        "LEFT_POSTERIOR_VOLUME": 1104.0,
        "LEFT_TOTAL_VOLUME": 2099.0,
        "RIGHT_ANTERIOR_VOLUME": 1010.0,
        "RIGHT_POSTERIOR_VOLUME": 997.0,
        "RIGHT_TOTAL_VOLUME": 2007.0,
        "BILATERAL_HIPPOCAMPUS_VOLUME": 4106.0,
        "HIPPOCAMPUS_ASYMMETRY": 0.0224062347783185,
    }


    clinical_example = {
        "MMSCORE": 26.0,
        "CDGLOBAL": 0.5,
        "CDRSB": 4.0,
        "PTEDUCAT": 20.0,

        "GENOTYPE": "4/4",
        "PTGENDER": 1.0,
        "PTRACCAT": 5,
        "PTETHCAT": 2.0,
        "PTMARRY": 1.0,

        "FHQMOMAD": 0.0,
        "FHQDADAD": 0.0,
        "FHQSIB": 0.0,

        "MH4CARD": 1.0,
        "MH9ENDO": 1.0,
        "MH2NEURL": 0.0,
        "MH3HEAD": 1.0,
        "MHPSYCH": 1.0,
    }


    mri_path = (
        example_dir
        / "example_mri_features.json"
    )

    clinical_path = (
        example_dir
        / "example_clinical_input.json"
    )


    mri_path.write_text(
        json.dumps(
            mri_example,
            indent=2,
        ),
        encoding="utf-8",
    )


    clinical_path.write_text(
        json.dumps(
            clinical_example,
            indent=2,
        ),
        encoding="utf-8",
    )


    return (
        mri_path,
        clinical_path,
    )


# =============================================================================
# CLI
# =============================================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run NeuroGuard AI on a completely new patient "
            "using either a raw NIfTI MRI or extracted MRI features plus clinical input."
        )
    )


    parser.add_argument(
        "--patient-id",
        required=False,
        help="New patient identifier.",
    )


    parser.add_argument(
        "--mri",
        required=False,
        help=(
            "Path to raw NIfTI MRI (.nii or .nii.gz). The frozen MRI extractor "
            "will automatically generate the eight classifier features."
        ),
    )


    parser.add_argument(
        "--mri-features",
        required=False,
        help=(
            "Path to an existing MRI feature JSON. Use this instead of --mri "
            "when the eight frozen classifier features are already available."
        ),
    )


    parser.add_argument(
        "--clinical",
        required=False,
        help="Path to clinical feature JSON.",
    )


    parser.add_argument(
        "--clinical-note",
        required=False,
        default=None,
        help="Optional free-text clinical note.",
    )


    parser.add_argument(
        "--create-example",
        action="store_true",
        help="Create example JSON input files.",
    )


    args = parser.parse_args()


    # =========================================================================
    # CREATE EXAMPLE
    # =========================================================================

    if args.create_example:

        heading(
            "CREATING EXAMPLE NEW-PATIENT INPUTS"
        )

        mri_path, clinical_path = (
            create_example_inputs()
        )

        print(
            "MRI example:"
        )

        print(
            mri_path
        )

        print()

        print(
            "Clinical example:"
        )

        print(
            clinical_path
        )

        print()

        print(
            "Example files created."
        )

        return


    # =========================================================================
    # VALIDATE CLI
    # =========================================================================

    if not args.patient_id:

        parser.error(
            "--patient-id is required."
        )


    if not args.mri and not args.mri_features:

        parser.error(
            "Provide exactly one MRI input: --mri RAW_SCAN.nii[.gz] "
            "or --mri-features FEATURES.json."
        )


    if args.mri and args.mri_features:

        parser.error(
            "Use only one MRI input mode at a time: --mri or --mri-features."
        )


    if not args.clinical:

        parser.error(
            "--clinical is required."
        )


    # =========================================================================
    # LOAD INPUTS
    # =========================================================================

    heading(
        "LOADING NEW PATIENT INPUTS"
    )


    clinical_input = load_json(
        args.clinical
    )


    print(
        "Patient ID:",
        args.patient_id
    )


    if args.mri:
        print(
            "Raw MRI file:",
            Path(args.mri).expanduser().resolve()
        )

        mri_features, generated_mri_feature_path = (
            extract_mri_features_from_raw_nifti(
                patient_id=args.patient_id,
                mri_path=args.mri,
            )
        )

        print()
        print(
            "Generated MRI feature file:",
            generated_mri_feature_path
        )

    else:
        mri_features = load_json(
            args.mri_features
        )

        print(
            "MRI feature file:",
            Path(
                args.mri_features
            ).resolve()
        )


    print(
        "Clinical input file:",
        Path(
            args.clinical
        ).resolve()
    )


    # =========================================================================
    # RUN
    # =========================================================================

    report = run_new_patient_inference(
        patient_id=args.patient_id,
        mri_features=mri_features,
        clinical_input=clinical_input,
        clinical_note=args.clinical_note,
        raw_mri_path=(
            str(
                Path(
                    args.mri
                ).expanduser().resolve()
            )
            if args.mri
            else None
        ),
    )


    print_report(
        report
    )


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
        "New-patient NeuroGuard inference complete."
    )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    main()