"""
genetic_risk_agent.py

NEUROGUARD AI - GENETIC & RISK FACTOR AGENT
===========================================

Purpose
-------
Provide a dedicated specialist analysis of genetic and risk-factor
information for NeuroGuard AI.

This agent does NOT retrain a new classifier.

It reads the already aligned patient data and summarizes:

Genetic information
-------------------
- APOE genotype

Family history
--------------
- Maternal dementia history
- Paternal dementia history
- Sibling dementia history

Medical risk history
--------------------
- Cardiovascular history
- Endocrine / metabolic history
- Neurological history
- Head injury history
- Psychiatric history

The agent generates:
- structured risk indicators
- a simple evidence score
- interpretable risk flags
- human-readable specialist summary

IMPORTANT
---------
This is a research decision-support component.

The risk score is an interpretable heuristic summary.
It is NOT a clinical diagnostic probability.

No model is retrained.
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


CLINICAL_DATA_PATH = (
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
    / "neuroguard_agents"
    / "genetic_risk_agent"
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

APOE_RISK_WEIGHTS = {
    "2/2": -1.0,
    "2/3": -0.5,
    "3/2": -0.5,
    "3/3": 0.0,
    "2/4": 1.0,
    "4/2": 1.0,
    "3/4": 1.5,
    "4/3": 1.5,
    "4/4": 3.0,
}


FAMILY_HISTORY_WEIGHTS = {
    "FHQMOMAD": 0.75,
    "FHQDADAD": 0.75,
    "FHQSIB": 0.50,
}


MEDICAL_HISTORY_WEIGHTS = {
    "MH4CARD": 0.40,
    "MH9ENDO": 0.35,
    "MH2NEURL": 0.60,
    "MH3HEAD": 0.50,
    "MHPSYCH": 0.30,
}


DISPLAY_NAMES = {

    "GENOTYPE":
        "APOE genotype",

    "FHQMOMAD":
        "Maternal dementia family history",

    "FHQDADAD":
        "Paternal dementia family history",

    "FHQSIB":
        "Sibling dementia family history",

    "MH4CARD":
        "Cardiovascular medical history",

    "MH9ENDO":
        "Endocrine / metabolic medical history",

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


def normalize_binary(value):

    if pd.isna(value):
        return None


    if isinstance(
        value,
        str,
    ):

        value = value.strip().lower()


        if value in {
            "1",
            "1.0",
            "yes",
            "true",
            "positive",
        }:

            return 1


        if value in {
            "0",
            "0.0",
            "no",
            "false",
            "negative",
        }:

            return 0


    try:

        numeric = float(
            value
        )


        if numeric > 0:

            return 1


        return 0


    except Exception:

        return None


def normalize_genotype(value):

    if pd.isna(value):
        return None


    value = str(
        value
    ).strip()


    value = value.replace(
        "\\",
        "/",
    )


    value = value.replace(
        "|",
        "/",
    )


    value = value.replace(
        " ",
        "",
    )


    return value


def classify_risk_score(score):

    if score < 0.5:

        return "LOW"


    if score < 2.0:

        return "MODERATE"


    if score < 3.5:

        return "ELEVATED"


    return "HIGH"


# =============================================================================
# LOAD DATA
# =============================================================================

heading(
    "LOADING GENETIC / RISK DATA"
)


if not CLINICAL_DATA_PATH.exists():

    raise FileNotFoundError(
        f"Clinical aligned dataset missing:\n"
        f"{CLINICAL_DATA_PATH}"
    )


clinical_df = pd.read_csv(
    CLINICAL_DATA_PATH
)


print(
    "Rows:",
    len(
        clinical_df
    )
)


print(
    "Unique PTIDs:",
    clinical_df[
        "PTID"
    ].nunique()
)


# =============================================================================
# GENETIC / RISK AGENT
# =============================================================================

def run_genetic_risk_agent(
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
                "NO_PATIENT_DATA",

            "ptid":
                ptid,

            "risk_score":
                None,

            "risk_level":
                None,

            "genetic_evidence":
                None,

            "family_history":
                None,

            "medical_history":
                None,

            "summary":
                (
                    "No aligned clinical/genetic record "
                    "is available for this patient."
                ),
        }


    row = patient.iloc[
        0
    ]


    # =========================================================================
    # APOE
    # =========================================================================

    genotype = normalize_genotype(
        row.get(
            "GENOTYPE"
        )
    )


    apoe_weight = APOE_RISK_WEIGHTS.get(
        genotype,
        0.0,
    )


    if genotype is None:

        apoe_interpretation = (
            "APOE genotype is unavailable."
        )


    elif genotype == "4/4":

        apoe_interpretation = (
            "Two APOE ε4 alleles are present in the "
            "recorded genotype."
        )


    elif "4" in genotype.split(
        "/"
    ):

        apoe_interpretation = (
            "At least one APOE ε4 allele is present in "
            "the recorded genotype."
        )


    elif genotype in {
        "2/2",
        "2/3",
        "3/2",
    }:

        apoe_interpretation = (
            "No APOE ε4 allele is present and an ε2 "
            "allele is present in the recorded genotype."
        )


    else:

        apoe_interpretation = (
            "No APOE ε4 allele is present in the "
            "recorded genotype."
        )


    # =========================================================================
    # FAMILY HISTORY
    # =========================================================================

    family_history = {}


    family_score = 0.0


    family_positive_count = 0


    for feature, weight in FAMILY_HISTORY_WEIGHTS.items():

        raw_value = row.get(
            feature
        )


        binary_value = normalize_binary(
            raw_value
        )


        positive = (
            binary_value == 1
        )


        if positive:

            family_score += weight

            family_positive_count += 1


        family_history[
            feature
        ] = {

            "display_name":
                DISPLAY_NAMES[
                    feature
                ],

            "raw_value":
                safe_value(
                    raw_value
                ),

            "positive":
                (
                    bool(
                        positive
                    )
                    if binary_value is not None
                    else None
                ),

            "weight":
                (
                    float(
                        weight
                    )
                    if positive
                    else 0.0
                ),
        }


    # =========================================================================
    # MEDICAL HISTORY
    # =========================================================================

    medical_history = {}


    medical_score = 0.0


    medical_positive_count = 0


    for feature, weight in MEDICAL_HISTORY_WEIGHTS.items():

        raw_value = row.get(
            feature
        )


        binary_value = normalize_binary(
            raw_value
        )


        positive = (
            binary_value == 1
        )


        if positive:

            medical_score += weight

            medical_positive_count += 1


        medical_history[
            feature
        ] = {

            "display_name":
                DISPLAY_NAMES[
                    feature
                ],

            "raw_value":
                safe_value(
                    raw_value
                ),

            "positive":
                (
                    bool(
                        positive
                    )
                    if binary_value is not None
                    else None
                ),

            "weight":
                (
                    float(
                        weight
                    )
                    if positive
                    else 0.0
                ),
        }


    # =========================================================================
    # TOTAL INTERPRETABLE RISK SCORE
    # =========================================================================

    total_score = (
        float(
            apoe_weight
        )
        +
        float(
            family_score
        )
        +
        float(
            medical_score
        )
    )


    risk_level = classify_risk_score(
        total_score
    )


    # =========================================================================
    # BUILD FLAGS
    # =========================================================================

    risk_flags = []


    if genotype is not None:

        if genotype == "4/4":

            risk_flags.append(
                "APOE_E4_HOMOZYGOUS"
            )


        elif "4" in genotype.split(
            "/"
        ):

            risk_flags.append(
                "APOE_E4_PRESENT"
            )


    if family_positive_count > 0:

        risk_flags.append(
            "POSITIVE_FAMILY_HISTORY"
        )


    if medical_history.get(
        "MH2NEURL",
        {},
    ).get(
        "positive"
    ):

        risk_flags.append(
            "NEUROLOGICAL_HISTORY"
        )


    if medical_history.get(
        "MH3HEAD",
        {},
    ).get(
        "positive"
    ):

        risk_flags.append(
            "HEAD_INJURY_HISTORY"
        )


    if medical_history.get(
        "MH4CARD",
        {},
    ).get(
        "positive"
    ):

        risk_flags.append(
            "CARDIOVASCULAR_HISTORY"
        )


    if medical_history.get(
        "MH9ENDO",
        {},
    ).get(
        "positive"
    ):

        risk_flags.append(
            "ENDOCRINE_METABOLIC_HISTORY"
        )


    if medical_history.get(
        "MHPSYCH",
        {},
    ).get(
        "positive"
    ):

        risk_flags.append(
            "PSYCHIATRIC_HISTORY"
        )


    # =========================================================================
    # HUMAN-READABLE SUMMARY
    # =========================================================================

    summary_parts = []


    summary_parts.append(
        apoe_interpretation
    )


    if family_positive_count == 0:

        summary_parts.append(
            (
                "No positive dementia family-history "
                "indicator is recorded in the available "
                "maternal, paternal, or sibling fields."
            )
        )


    elif family_positive_count == 1:

        summary_parts.append(
            (
                "One positive dementia family-history "
                "indicator is recorded."
            )
        )


    else:

        summary_parts.append(
            (
                f"{family_positive_count} positive dementia "
                "family-history indicators are recorded."
            )
        )


    if medical_positive_count == 0:

        summary_parts.append(
            (
                "No positive medical-history risk indicator "
                "is present among the modeled history fields."
            )
        )


    else:

        summary_parts.append(
            (
                f"{medical_positive_count} positive medical-history "
                "risk indicator(s) are present among the modeled "
                "history fields."
            )
        )


    summary_parts.append(
        (
            f"The Genetic/Risk Agent assigns an interpretable "
            f"risk-evidence level of {risk_level}. "
            "This is a rule-based evidence summary and is not "
            "a diagnostic probability."
        )
    )


    summary = " ".join(
        summary_parts
    )


    # =========================================================================
    # RETURN
    # =========================================================================

    return {

        "status":
            "OK",

        "ptid":
            ptid,

        "genetic_evidence":
            {

                "genotype":
                    genotype,

                "apoe_weight":
                    float(
                        apoe_weight
                    ),

                "interpretation":
                    apoe_interpretation,
            },

        "family_history":
            family_history,

        "medical_history":
            medical_history,

        "score_components":
            {

                "apoe":
                    float(
                        apoe_weight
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
            float(
                total_score
            ),

        "risk_level":
            risk_level,

        "risk_flags":
            risk_flags,

        "summary":
            summary,

        "method":
            (
                "Rule-based specialist evidence summary using "
                "existing APOE, family-history, and medical-history "
                "variables from the aligned clinical dataset."
            ),

        "warning":
            (
                "The genetic/risk score is an interpretable "
                "research heuristic. It is not a validated "
                "clinical probability and must not be interpreted "
                "as a standalone diagnosis."
            ),
    }


# =============================================================================
# SAVE REPORT
# =============================================================================

def save_genetic_risk_report(
    result,
):

    ptid = result[
        "ptid"
    ]


    path = (
        REPORT_DIR
        /
        f"{ptid}_genetic_risk_report.json"
    )


    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
        )


    return path


# =============================================================================
# PRINT REPORT
# =============================================================================

def print_genetic_risk_report(
    result,
):

    heading(
        "NEUROGUARD GENETIC / RISK AGENT REPORT"
    )


    print(
        "PTID:",
        result[
            "ptid"
        ]
    )


    print(
        "Status:",
        result[
            "status"
        ]
    )


    if result[
        "status"
    ] != "OK":

        print(
            result[
                "summary"
            ]
        )

        return


    print()


    print(
        "APOE GENETIC EVIDENCE"
    )

    print(
        "-" * 100
    )


    print(
        "Genotype:",
        result[
            "genetic_evidence"
        ][
            "genotype"
        ]
    )


    print(
        "APOE evidence weight:",
        result[
            "genetic_evidence"
        ][
            "apoe_weight"
        ]
    )


    print(
        "Interpretation:"
    )


    print(
        result[
            "genetic_evidence"
        ][
            "interpretation"
        ]
    )


    print()


    print(
        "FAMILY HISTORY"
    )

    print(
        "-" * 100
    )


    for item in result[
        "family_history"
    ].values():

        print(
            f"{item['display_name']}: "
            f"{item['raw_value']} "
            f"| Positive={item['positive']}"
        )


    print()


    print(
        "MEDICAL HISTORY"
    )

    print(
        "-" * 100
    )


    for item in result[
        "medical_history"
    ].values():

        print(
            f"{item['display_name']}: "
            f"{item['raw_value']} "
            f"| Positive={item['positive']}"
        )


    print()


    print(
        "RISK EVIDENCE SUMMARY"
    )

    print(
        "-" * 100
    )


    print(
        "APOE component:",
        result[
            "score_components"
        ][
            "apoe"
        ]
    )


    print(
        "Family-history component:",
        result[
            "score_components"
        ][
            "family_history"
        ]
    )


    print(
        "Medical-history component:",
        result[
            "score_components"
        ][
            "medical_history"
        ]
    )


    print(
        "Total evidence score:",
        result[
            "risk_score"
        ]
    )


    print(
        "Risk evidence level:",
        result[
            "risk_level"
        ]
    )


    print(
        "Risk flags:",
        (
            ", ".join(
                result[
                    "risk_flags"
                ]
            )
            if result[
                "risk_flags"
            ]
            else "None"
        )
    )


    print()


    print(
        "SUMMARY"
    )

    print(
        "-" * 100
    )


    print(
        result[
            "summary"
        ]
    )


    print()


    print(
        "WARNING"
    )

    print(
        "-" * 100
    )


    print(
        result[
            "warning"
        ]
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    heading(
        "NEUROGUARD AI GENETIC / RISK AGENT"
    )


    if len(
        sys.argv
    ) >= 2:

        ptid = sys.argv[
            1
        ]

    else:

        ptid = str(
            clinical_df.iloc[
                0
            ][
                "PTID"
            ]
        )


        print(
            "No PTID provided."
        )


        print(
            "Using default demo patient:",
            ptid
        )


    result = run_genetic_risk_agent(
        ptid
    )


    print_genetic_risk_report(
        result
    )


    if result[
        "status"
    ] == "OK":

        output_path = save_genetic_risk_report(
            result
        )


        heading(
            "REPORT SAVED"
        )


        print(
            output_path
        )


    print()


    print(
        "Genetic / Risk Agent complete."
    )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":

    main()