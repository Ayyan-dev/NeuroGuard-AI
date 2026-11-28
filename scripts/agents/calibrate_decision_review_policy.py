"""
calibrate_decision_review_policy.py

NEUROGUARD AI - DECISION REVIEW POLICY CALIBRATION
==================================================

Purpose
-------
Choose a confidence threshold for the Decision Agent using ONLY
the frozen VALIDATION split.

The threshold determines when an agreement between MRI and Clinical
Agents is considered sufficiently confident to avoid manual review.

IMPORTANT
---------
- No model is retrained.
- TEST data is NOT used for threshold selection.
- The threshold is selected only from VALIDATION patients.
- After selection, the threshold can be frozen and applied once to TEST.

Policy concept
--------------
If both agents agree:

    Clinical confidence >= threshold
        -> AGREEMENT_HIGH_CONFIDENCE
        -> Review required = False

    Clinical confidence < threshold
        -> AGREEMENT_LOW_CONFIDENCE
        -> Review required = True

If agents disagree:

    -> Review required = True

Metrics
-------
For each threshold:
- Validation patients
- Accepted without review
- Sent for review
- Review rate
- Accuracy among accepted patients
- Errors among accepted patients
- Total errors captured by review
- Error capture rate
- Overall final prediction accuracy

The final prediction itself remains clinical-dominant.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)


# =============================================================================
# PATHS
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


from run_neuroguard_agents import (
    run_mri_agent,
    run_clinical_agent,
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
    / "neuroguard_agents"
    / "review_policy"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


THRESHOLD_RESULTS_PATH = (
    OUTPUT_DIR
    / "validation_threshold_results.csv"
)


VALIDATION_CASES_PATH = (
    OUTPUT_DIR
    / "validation_agent_cases.csv"
)


SELECTED_POLICY_PATH = (
    OUTPUT_DIR
    / "selected_review_policy.txt"
)


# =============================================================================
# CONFIGURATION
# =============================================================================

THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
]


# Minimum acceptable accuracy among cases that are automatically accepted.
#
# This is intentionally conservative for a research decision-support system.
MIN_ACCEPTED_ACCURACY = 0.95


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
    }


# =============================================================================
# LOAD FROZEN VALIDATION SPLIT
# =============================================================================

heading(
    "LOADING FROZEN VALIDATION SPLIT"
)


split_df = pd.read_csv(
    SPLIT_PATH
)


validation_df = split_df[
    split_df[
        "SPLIT"
    ]
    ==
    "VALIDATION"
].copy()


print(
    "Total split rows:",
    len(
        split_df
    )
)


print(
    "Validation patients:",
    len(
        validation_df
    )
)


print()


print(
    "Validation diagnosis counts:"
)


print(
    validation_df[
        "DIAGNOSIS"
    ].value_counts()
)


if len(
    validation_df
) != 58:

    print()

    print(
        "WARNING:"
    )

    print(
        "Expected 58 validation patients but found",
        len(
            validation_df
        )
    )


# =============================================================================
# RUN FROZEN AGENTS
# =============================================================================

heading(
    "RUNNING FROZEN AGENTS ON VALIDATION SET"
)


rows = []


for index, (_, patient) in enumerate(
    validation_df.iterrows(),
    start=1,
):

    ptid = patient[
        "PTID"
    ]


    true_label = patient[
        "DIAGNOSIS"
    ]


    mri_result = run_mri_agent(
        ptid
    )


    clinical_result = run_clinical_agent(
        ptid
    )


    mri_prediction = mri_result[
        "prediction"
    ]


    clinical_prediction = clinical_result[
        "prediction"
    ]


    clinical_confidence = clinical_result[
        "confidence"
    ]


    agents_agree = (
        mri_prediction
        ==
        clinical_prediction
    )


    # Final prediction remains clinical-dominant.
    final_prediction = clinical_prediction


    final_correct = (
        final_prediction
        ==
        true_label
    )


    rows.append(
        {

            "PTID":
                ptid,

            "DIAGNOSIS":
                true_label,

            "MRI_PREDICTION":
                mri_prediction,

            "MRI_CONFIDENCE":
                mri_result[
                    "confidence"
                ],

            "CLINICAL_PREDICTION":
                clinical_prediction,

            "CLINICAL_CONFIDENCE":
                clinical_confidence,

            "AGENTS_AGREE":
                agents_agree,

            "FINAL_PREDICTION":
                final_prediction,

            "FINAL_CORRECT":
                final_correct,
        }
    )


    print(
        f"[{index:02d}/{len(validation_df)}] "
        f"{ptid} | "
        f"True={true_label} | "
        f"MRI={mri_prediction} | "
        f"Clinical={clinical_prediction} | "
        f"ClinicalConf={clinical_confidence:.4f} | "
        f"{'CORRECT' if final_correct else 'WRONG'}"
    )


cases_df = pd.DataFrame(
    rows
)


cases_df.to_csv(
    VALIDATION_CASES_PATH,
    index=False,
)


# =============================================================================
# BASELINE VALIDATION PERFORMANCE
# =============================================================================

heading(
    "BASELINE VALIDATION PERFORMANCE"
)


baseline_metrics = calculate_metrics(
    cases_df[
        "DIAGNOSIS"
    ],
    cases_df[
        "FINAL_PREDICTION"
    ],
)


print(
    "Accuracy:",
    f"{baseline_metrics['accuracy']:.4f}"
)


print(
    "Balanced accuracy:",
    f"{baseline_metrics['balanced_accuracy']:.4f}"
)


print(
    "Macro F1:",
    f"{baseline_metrics['macro_f1']:.4f}"
)


total_errors = int(
    (
        ~cases_df[
            "FINAL_CORRECT"
        ]
    ).sum()
)


print(
    "Total validation errors:",
    total_errors
)


# =============================================================================
# THRESHOLD SEARCH
# =============================================================================

heading(
    "VALIDATION REVIEW THRESHOLD SEARCH"
)


threshold_rows = []


for threshold in THRESHOLDS:

    # -------------------------------------------------------------------------
    # Automatically accepted only when:
    # 1. MRI and Clinical agree
    # 2. Clinical confidence reaches threshold
    # -------------------------------------------------------------------------

    accepted_mask = (
        cases_df[
            "AGENTS_AGREE"
        ]
        &
        (
            cases_df[
                "CLINICAL_CONFIDENCE"
            ]
            >=
            threshold
        )
    )


    review_mask = ~accepted_mask


    accepted_df = cases_df[
        accepted_mask
    ]


    review_df = cases_df[
        review_mask
    ]


    accepted_count = len(
        accepted_df
    )


    review_count = len(
        review_df
    )


    accepted_rate = (
        accepted_count
        /
        len(
            cases_df
        )
    )


    review_rate = (
        review_count
        /
        len(
            cases_df
        )
    )


    # -------------------------------------------------------------------------
    # Accuracy among automatically accepted patients.
    # -------------------------------------------------------------------------

    if accepted_count > 0:

        accepted_accuracy = float(
            accepted_df[
                "FINAL_CORRECT"
            ].mean()
        )


        accepted_errors = int(
            (
                ~accepted_df[
                    "FINAL_CORRECT"
                ]
            ).sum()
        )

    else:

        accepted_accuracy = np.nan

        accepted_errors = 0


    # -------------------------------------------------------------------------
    # Errors captured by review.
    # -------------------------------------------------------------------------

    errors_in_review = int(
        (
            ~review_df[
                "FINAL_CORRECT"
            ]
        ).sum()
    )


    if total_errors > 0:

        error_capture_rate = (
            errors_in_review
            /
            total_errors
        )

    else:

        error_capture_rate = 1.0


    threshold_rows.append(
        {

            "THRESHOLD":
                threshold,

            "TOTAL_PATIENTS":
                len(
                    cases_df
                ),

            "ACCEPTED_PATIENTS":
                accepted_count,

            "REVIEW_PATIENTS":
                review_count,

            "ACCEPTED_RATE":
                accepted_rate,

            "REVIEW_RATE":
                review_rate,

            "ACCEPTED_ACCURACY":
                accepted_accuracy,

            "ACCEPTED_ERRORS":
                accepted_errors,

            "TOTAL_ERRORS":
                total_errors,

            "ERRORS_CAPTURED_BY_REVIEW":
                errors_in_review,

            "ERROR_CAPTURE_RATE":
                error_capture_rate,

            "OVERALL_ACCURACY":
                baseline_metrics[
                    "accuracy"
                ],
        }
    )


threshold_df = pd.DataFrame(
    threshold_rows
)


threshold_df.to_csv(
    THRESHOLD_RESULTS_PATH,
    index=False,
)


print(
    threshold_df[
        [
            "THRESHOLD",
            "ACCEPTED_PATIENTS",
            "REVIEW_PATIENTS",
            "REVIEW_RATE",
            "ACCEPTED_ACCURACY",
            "ACCEPTED_ERRORS",
            "ERRORS_CAPTURED_BY_REVIEW",
            "ERROR_CAPTURE_RATE",
        ]
    ].to_string(
        index=False
    )
)


# =============================================================================
# SELECT POLICY
# =============================================================================

heading(
    "SELECTING REVIEW POLICY"
)


# -------------------------------------------------------------------------
# Selection rule:
#
# 1. Accepted accuracy must be >= MIN_ACCEPTED_ACCURACY.
# 2. Among those thresholds, prefer the LOWEST review workload.
# 3. If tied, prefer higher error-capture rate.
# 4. If still tied, prefer the lower threshold.
#
# This avoids choosing the threshold by inspecting TEST outcomes.
# -------------------------------------------------------------------------

eligible = threshold_df[
    (
        threshold_df[
            "ACCEPTED_ACCURACY"
        ]
        >=
        MIN_ACCEPTED_ACCURACY
    )
].copy()


if len(
    eligible
) == 0:

    print(
        "No threshold achieved the required accepted-case accuracy."
    )


    # Fallback:
    # maximize accepted accuracy,
    # then minimize review rate.
    selected = (
        threshold_df
        .sort_values(
            by=[
                "ACCEPTED_ACCURACY",
                "REVIEW_RATE",
                "ERROR_CAPTURE_RATE",
                "THRESHOLD",
            ],
            ascending=[
                False,
                True,
                False,
                True,
            ],
        )
        .iloc[
            0
        ]
    )


    selection_reason = (
        "Fallback policy: no threshold reached the predefined "
        f"{MIN_ACCEPTED_ACCURACY:.0%} accepted-case accuracy target. "
        "Selected the threshold with the strongest validation "
        "accepted-case accuracy while limiting review workload."
    )


else:

    selected = (
        eligible
        .sort_values(
            by=[
                "REVIEW_RATE",
                "ERROR_CAPTURE_RATE",
                "ACCEPTED_ACCURACY",
                "THRESHOLD",
            ],
            ascending=[
                True,
                False,
                False,
                True,
            ],
        )
        .iloc[
            0
        ]
    )


    selection_reason = (
        "Selected using VALIDATION only. "
        f"Required accepted-case accuracy >= "
        f"{MIN_ACCEPTED_ACCURACY:.0%}, then minimized review workload."
    )


selected_threshold = float(
    selected[
        "THRESHOLD"
    ]
)


print(
    "Selected threshold:",
    f"{selected_threshold:.2f}"
)


print(
    "Accepted patients:",
    int(
        selected[
            "ACCEPTED_PATIENTS"
        ]
    )
)


print(
    "Review patients:",
    int(
        selected[
            "REVIEW_PATIENTS"
        ]
    )
)


print(
    "Review rate:",
    f"{selected['REVIEW_RATE']:.2%}"
)


print(
    "Accepted-case accuracy:",
    f"{selected['ACCEPTED_ACCURACY']:.4f}"
)


print(
    "Accepted errors:",
    int(
        selected[
            "ACCEPTED_ERRORS"
        ]
    )
)


print(
    "Errors captured by review:",
    int(
        selected[
            "ERRORS_CAPTURED_BY_REVIEW"
        ]
    ),
    "/",
    total_errors,
)


print(
    "Error capture rate:",
    f"{selected['ERROR_CAPTURE_RATE']:.2%}"
)


print()


print(
    "Selection reason:"
)


print(
    selection_reason
)


# =============================================================================
# AGREEMENT ANALYSIS AT SELECTED THRESHOLD
# =============================================================================

heading(
    "SELECTED POLICY VALIDATION BREAKDOWN"
)


accepted_mask = (
    cases_df[
        "AGENTS_AGREE"
    ]
    &
    (
        cases_df[
            "CLINICAL_CONFIDENCE"
        ]
        >=
        selected_threshold
    )
)


selected_cases = cases_df.copy()


selected_cases[
    "REVIEW_REQUIRED"
] = ~accepted_mask


selected_cases[
    "POLICY_STATUS"
] = np.where(

    ~selected_cases[
        "AGENTS_AGREE"
    ],

    "DISAGREEMENT_REVIEW",

    np.where(

        selected_cases[
            "CLINICAL_CONFIDENCE"
        ]
        >=
        selected_threshold,

        "AGREEMENT_HIGH_CONFIDENCE",

        "AGREEMENT_LOW_CONFIDENCE",
    ),
)


print(
    "Policy status counts:"
)


print(
    selected_cases[
        "POLICY_STATUS"
    ].value_counts().to_string()
)


print()


print(
    "Review-required counts:"
)


print(
    selected_cases[
        "REVIEW_REQUIRED"
    ].value_counts().to_string()
)


# =============================================================================
# SAVE SELECTED POLICY
# =============================================================================

policy_lines = []


policy_lines.append(
    "NEUROGUARD AI - SELECTED DECISION REVIEW POLICY"
)


policy_lines.append(
    "=" * 75
)


policy_lines.append(
    ""
)


policy_lines.append(
    "Calibration dataset: VALIDATION split only"
)


policy_lines.append(
    f"Validation patients: {len(cases_df)}"
)


policy_lines.append(
    ""
)


policy_lines.append(
    f"Selected clinical confidence threshold: "
    f"{selected_threshold:.2f}"
)


policy_lines.append(
    ""
)


policy_lines.append(
    "Decision policy:"
)


policy_lines.append(
    (
        "If MRI and Clinical Agent agree AND "
        f"Clinical confidence >= {selected_threshold:.2f}:"
    )
)


policy_lines.append(
    "    AGREEMENT_HIGH_CONFIDENCE"
)


policy_lines.append(
    "    Review required = False"
)


policy_lines.append(
    ""
)


policy_lines.append(
    (
        "If MRI and Clinical Agent agree BUT "
        f"Clinical confidence < {selected_threshold:.2f}:"
    )
)


policy_lines.append(
    "    AGREEMENT_LOW_CONFIDENCE"
)


policy_lines.append(
    "    Review required = True"
)


policy_lines.append(
    ""
)


policy_lines.append(
    "If MRI and Clinical Agent disagree:"
)


policy_lines.append(
    "    Review required = True"
)


policy_lines.append(
    "    Final prediction remains Clinical Agent prediction"
)


policy_lines.append(
    ""
)


policy_lines.append(
    "Validation policy statistics:"
)


policy_lines.append(
    f"Accepted patients: "
    f"{int(selected['ACCEPTED_PATIENTS'])}"
)


policy_lines.append(
    f"Review patients: "
    f"{int(selected['REVIEW_PATIENTS'])}"
)


policy_lines.append(
    f"Review rate: "
    f"{selected['REVIEW_RATE']:.2%}"
)


policy_lines.append(
    f"Accepted-case accuracy: "
    f"{selected['ACCEPTED_ACCURACY']:.4f}"
)


policy_lines.append(
    f"Errors captured by review: "
    f"{int(selected['ERRORS_CAPTURED_BY_REVIEW'])}/{total_errors}"
)


policy_lines.append(
    f"Error capture rate: "
    f"{selected['ERROR_CAPTURE_RATE']:.2%}"
)


policy_lines.append(
    ""
)


policy_lines.append(
    "Selection methodology:"
)


policy_lines.append(
    selection_reason
)


policy_lines.append(
    ""
)


policy_lines.append(
    "IMPORTANT:"
)


policy_lines.append(
    (
        "TEST data was not used to select this threshold. "
        "The policy must now be frozen before final TEST evaluation."
    )
)


SELECTED_POLICY_PATH.write_text(
    "\n".join(
        policy_lines
    ),
    encoding="utf-8",
)


# =============================================================================
# COMPLETE
# =============================================================================

heading(
    "DECISION REVIEW POLICY CALIBRATION COMPLETE"
)


print(
    "Frozen threshold candidate:",
    f"{selected_threshold:.2f}"
)


print()


print(
    "Threshold results:"
)

print(
    THRESHOLD_RESULTS_PATH
)


print()


print(
    "Validation cases:"
)

print(
    VALIDATION_CASES_PATH
)


print()


print(
    "Selected policy:"
)

print(
    SELECTED_POLICY_PATH
)


print()


print(
    "No model was retrained."
)


print(
    "TEST split was not used for threshold selection."
)