"""
evaluate_neuroguard_agents.py

NeuroGuard AI - Held-Out Multi-Agent Evaluation
================================================

Evaluates the frozen:
- MRI Agent
- Clinical Agent
- Decision Agent

on the 58 held-out TEST patients.

No model training is performed here.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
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
    run_decision_agent,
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
    / "evaluation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

PREDICTIONS_PATH = (
    OUTPUT_DIR
    / "test_agent_predictions.csv"
)

DISAGREEMENT_PATH = (
    OUTPUT_DIR
    / "agent_disagreement_cases.csv"
)

REVIEW_PATH = (
    OUTPUT_DIR
    / "review_required_cases.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "test_agent_evaluation_summary.txt"
)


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
    }


def print_metrics(
    name,
    result,
):

    print(
        name
    )

    print(
        "Accuracy:",
        f"{result['accuracy']:.4f}"
    )

    print(
        "Balanced accuracy:",
        f"{result['balanced_accuracy']:.4f}"
    )

    print(
        "Macro F1:",
        f"{result['macro_f1']:.4f}"
    )

    print(
        "Weighted F1:",
        f"{result['weighted_f1']:.4f}"
    )

    print()


# =============================================================================
# LOAD TEST SPLIT
# =============================================================================

heading(
    "LOADING FROZEN TEST SPLIT"
)


split_df = pd.read_csv(
    SPLIT_PATH
)


test_df = split_df[
    split_df[
        "SPLIT"
    ]
    ==
    "TEST"
].copy()


print(
    "Total split rows:",
    len(
        split_df
    )
)


print(
    "Held-out TEST patients:",
    len(
        test_df
    )
)


print()


print(
    "TEST diagnosis counts:"
)


print(
    test_df[
        "DIAGNOSIS"
    ].value_counts()
)


if len(
    test_df
) != 58:

    print()

    print(
        "WARNING:"
    )

    print(
        "Expected 58 TEST patients but found",
        len(
            test_df
        )
    )


# =============================================================================
# RUN AGENTS
# =============================================================================

heading(
    "RUNNING NEUROGUARD AGENTS ON HELD-OUT TEST SET"
)


rows = []


for index, (_, patient) in enumerate(
    test_df.iterrows(),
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


    decision_result = run_decision_agent(
        mri_result,
        clinical_result,
    )


    mri_prediction = mri_result[
        "prediction"
    ]


    clinical_prediction = clinical_result[
        "prediction"
    ]


    final_prediction = decision_result[
        "final_prediction"
    ]


    mri_correct = (
        mri_prediction
        ==
        true_label
    )


    clinical_correct = (
        clinical_prediction
        ==
        true_label
    )


    final_correct = (
        final_prediction
        ==
        true_label
    )


    agents_agree = (
        mri_prediction
        ==
        clinical_prediction
    )


    mri_qc = None


    if (
        mri_result[
            "status"
        ]
        ==
        "OK"
        and
        mri_result[
            "evidence"
        ]
        is not None
    ):

        mri_qc = mri_result[
            "evidence"
        ].get(
            "mri_qc"
        )


    if (
        mri_correct
        and
        clinical_correct
    ):

        error_pattern = (
            "BOTH_CORRECT"
        )


    elif (
        clinical_correct
        and
        not mri_correct
    ):

        error_pattern = (
            "CLINICAL_CORRECT_MRI_WRONG"
        )


    elif (
        mri_correct
        and
        not clinical_correct
    ):

        error_pattern = (
            "MRI_CORRECT_CLINICAL_WRONG"
        )


    else:

        error_pattern = (
            "BOTH_WRONG"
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

            "MRI_CORRECT":
                mri_correct,

            "MRI_QC":
                mri_qc,

            "CLINICAL_PREDICTION":
                clinical_prediction,

            "CLINICAL_CONFIDENCE":
                clinical_result[
                    "confidence"
                ],

            "CLINICAL_CORRECT":
                clinical_correct,

            "AGENTS_AGREE":
                agents_agree,

            "AGREEMENT_STATUS":
                decision_result[
                    "agreement_status"
                ],

            "REVIEW_REQUIRED":
                decision_result[
                    "review_required"
                ],

            "FINAL_PREDICTION":
                final_prediction,

            "FINAL_CONFIDENCE":
                decision_result[
                    "confidence"
                ],

            "FINAL_CORRECT":
                final_correct,

            "ERROR_PATTERN":
                error_pattern,
        }
    )


    print(
        f"[{index:02d}/{len(test_df)}] "
        f"{ptid} | "
        f"True={true_label} | "
        f"MRI={mri_prediction} | "
        f"Clinical={clinical_prediction} | "
        f"Final={final_prediction} | "
        f"{'CORRECT' if final_correct else 'WRONG'}"
    )


results = pd.DataFrame(
    rows
)


results.to_csv(
    PREDICTIONS_PATH,
    index=False,
)


# =============================================================================
# PERFORMANCE
# =============================================================================

heading(
    "HELD-OUT TEST PERFORMANCE"
)


y_true = results[
    "DIAGNOSIS"
]


mri_metrics = calculate_metrics(
    y_true,
    results[
        "MRI_PREDICTION"
    ],
)


clinical_metrics = calculate_metrics(
    y_true,
    results[
        "CLINICAL_PREDICTION"
    ],
)


decision_metrics = calculate_metrics(
    y_true,
    results[
        "FINAL_PREDICTION"
    ],
)


print_metrics(
    "MRI AGENT",
    mri_metrics,
)


print_metrics(
    "CLINICAL AGENT",
    clinical_metrics,
)


print_metrics(
    "DECISION AGENT",
    decision_metrics,
)


# =============================================================================
# AGREEMENT
# =============================================================================

heading(
    "AGENT AGREEMENT ANALYSIS"
)


agreement_count = int(
    results[
        "AGENTS_AGREE"
    ].sum()
)


disagreement_count = (
    len(
        results
    )
    -
    agreement_count
)


agreement_rate = (
    agreement_count
    /
    len(
        results
    )
)


disagreement_rate = (
    disagreement_count
    /
    len(
        results
    )
)


print(
    "Agent agreement:",
    agreement_count,
    f"({agreement_rate:.2%})"
)


print(
    "Agent disagreement:",
    disagreement_count,
    f"({disagreement_rate:.2%})"
)


agree_df = results[
    results[
        "AGENTS_AGREE"
    ]
]


disagree_df = results[
    ~results[
        "AGENTS_AGREE"
    ]
]


if len(
    agree_df
) > 0:

    agreement_accuracy = accuracy_score(
        agree_df[
            "DIAGNOSIS"
        ],
        agree_df[
            "FINAL_PREDICTION"
        ],
    )


    print(
        "Final accuracy when agents agree:",
        f"{agreement_accuracy:.4f}"
    )


if len(
    disagree_df
) > 0:

    disagreement_accuracy = accuracy_score(
        disagree_df[
            "DIAGNOSIS"
        ],
        disagree_df[
            "FINAL_PREDICTION"
        ],
    )


    print(
        "Final accuracy when agents disagree:",
        f"{disagreement_accuracy:.4f}"
    )


# =============================================================================
# ERROR PATTERNS
# =============================================================================

heading(
    "CROSS-MODAL ERROR PATTERNS"
)


pattern_counts = results[
    "ERROR_PATTERN"
].value_counts()


print(
    pattern_counts.to_string()
)


# =============================================================================
# REVIEW FLAGS
# =============================================================================

heading(
    "DECISION AGENT REVIEW FLAGS"
)


review_count = int(
    results[
        "REVIEW_REQUIRED"
    ].sum()
)


print(
    "Cases requiring review:",
    review_count
)


print(
    "Cases not requiring review:",
    len(
        results
    )
    -
    review_count
)


print()


print(
    "Agreement status:"
)


print(
    results[
        "AGREEMENT_STATUS"
    ].value_counts().to_string()
)


# =============================================================================
# MRI QC
# =============================================================================

heading(
    "MRI QC ANALYSIS"
)


print(
    results[
        "MRI_QC"
    ].value_counts(
        dropna=False
    ).to_string()
)


for qc_status in [
    "PASS",
    "REVIEW",
]:

    subset = results[
        results[
            "MRI_QC"
        ]
        ==
        qc_status
    ]


    if len(
        subset
    ) == 0:

        continue


    mri_accuracy = accuracy_score(
        subset[
            "DIAGNOSIS"
        ],
        subset[
            "MRI_PREDICTION"
        ],
    )


    decision_accuracy = accuracy_score(
        subset[
            "DIAGNOSIS"
        ],
        subset[
            "FINAL_PREDICTION"
        ],
    )


    print()


    print(
        qc_status,
        "subjects:",
        len(
            subset
        )
    )


    print(
        "MRI Agent accuracy:",
        f"{mri_accuracy:.4f}"
    )


    print(
        "Decision Agent accuracy:",
        f"{decision_accuracy:.4f}"
    )


# =============================================================================
# CLASSIFICATION REPORT
# =============================================================================

heading(
    "DECISION AGENT CLASSIFICATION REPORT"
)


report_text = classification_report(
    y_true,
    results[
        "FINAL_PREDICTION"
    ],
    labels=[
        "CN",
        "MCI",
        "AD",
    ],
    digits=4,
    zero_division=0,
)


print(
    report_text
)


# =============================================================================
# CONFUSION MATRIX
# =============================================================================

heading(
    "DECISION AGENT CONFUSION MATRIX"
)


cm = confusion_matrix(
    y_true,
    results[
        "FINAL_PREDICTION"
    ],
    labels=[
        "CN",
        "MCI",
        "AD",
    ],
)


print(
    cm
)


# =============================================================================
# SAVE SPECIAL CASES
# =============================================================================

disagree_df.to_csv(
    DISAGREEMENT_PATH,
    index=False,
)


review_df = results[
    results[
        "REVIEW_REQUIRED"
    ]
].copy()


review_df.to_csv(
    REVIEW_PATH,
    index=False,
)


# =============================================================================
# SUMMARY
# =============================================================================

summary_lines = []


summary_lines.append(
    "NEUROGUARD AI HELD-OUT MULTI-AGENT EVALUATION"
)


summary_lines.append(
    "=" * 75
)


summary_lines.append(
    ""
)


summary_lines.append(
    f"Test patients: {len(results)}"
)


summary_lines.append(
    ""
)


summary_lines.append(
    "MRI AGENT"
)


summary_lines.append(
    f"Accuracy: "
    f"{mri_metrics['accuracy']:.4f}"
)


summary_lines.append(
    f"Balanced accuracy: "
    f"{mri_metrics['balanced_accuracy']:.4f}"
)


summary_lines.append(
    f"Macro F1: "
    f"{mri_metrics['macro_f1']:.4f}"
)


summary_lines.append(
    ""
)


summary_lines.append(
    "CLINICAL AGENT"
)


summary_lines.append(
    f"Accuracy: "
    f"{clinical_metrics['accuracy']:.4f}"
)


summary_lines.append(
    f"Balanced accuracy: "
    f"{clinical_metrics['balanced_accuracy']:.4f}"
)


summary_lines.append(
    f"Macro F1: "
    f"{clinical_metrics['macro_f1']:.4f}"
)


summary_lines.append(
    ""
)


summary_lines.append(
    "DECISION AGENT"
)


summary_lines.append(
    f"Accuracy: "
    f"{decision_metrics['accuracy']:.4f}"
)


summary_lines.append(
    f"Balanced accuracy: "
    f"{decision_metrics['balanced_accuracy']:.4f}"
)


summary_lines.append(
    f"Macro F1: "
    f"{decision_metrics['macro_f1']:.4f}"
)


summary_lines.append(
    ""
)


summary_lines.append(
    "AGREEMENT"
)


summary_lines.append(
    f"Agreement: "
    f"{agreement_count}/{len(results)} "
    f"({agreement_rate:.2%})"
)


summary_lines.append(
    f"Disagreement: "
    f"{disagreement_count}/{len(results)} "
    f"({disagreement_rate:.2%})"
)


summary_lines.append(
    ""
)


summary_lines.append(
    "ERROR PATTERNS"
)


for name, count in pattern_counts.items():

    summary_lines.append(
        f"{name}: {count}"
    )


summary_lines.append(
    ""
)


summary_lines.append(
    f"Review-required cases: "
    f"{review_count}"
)


summary_lines.append(
    ""
)


summary_lines.append(
    "DECISION AGENT CLASSIFICATION REPORT"
)


summary_lines.append(
    report_text
)


summary_lines.append(
    ""
)


summary_lines.append(
    "CONFUSION MATRIX [CN, MCI, AD]"
)


summary_lines.append(
    np.array2string(
        cm
    )
)


summary_lines.append(
    ""
)


summary_lines.append(
    "Interpretation:"
)


summary_lines.append(
    (
        "The Clinical Agent is the validated primary "
        "prediction branch. The MRI Agent supplies "
        "independent structural evidence. Cross-modal "
        "disagreement is explicitly flagged for review."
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
    "NEUROGUARD AGENT EVALUATION COMPLETE"
)


print(
    "Predictions:"
)

print(
    PREDICTIONS_PATH
)


print()


print(
    "Disagreement cases:"
)

print(
    DISAGREEMENT_PATH
)


print()


print(
    "Review cases:"
)

print(
    REVIEW_PATH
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


print(
    "Only the frozen 58-patient TEST set was evaluated."
)