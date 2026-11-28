"""
run_neuroguard_orchestrator.py

NEUROGUARD AI - FINAL MULTI-AGENT ORCHESTRATOR
==============================================

Purpose
-------
Run the complete NeuroGuard AI specialist-agent workflow for one patient.

Integrated components
---------------------
1. MRI Agent
2. Clinical Agent
3. Decision Agent
4. Explainability Agent
5. Genetic / Risk Agent
6. Clinical NLP Agent
7. Medical Literature RAG Agent
8. Final Orchestrator

The orchestrator:
- preserves the frozen MRI and Clinical model predictions
- preserves the validation-selected Decision Agent policy
- adds genetic / risk-factor context
- analyzes optional clinical text
- builds a patient-specific literature query
- retrieves supporting medical research evidence
- combines all specialist outputs
- saves one complete NeuroGuard JSON report

IMPORTANT
---------
No model is retrained.

The Genetic/Risk and NLP evidence scores are heuristic specialist summaries.
They do not override the frozen Decision Agent.

Retrieved literature is supporting research context only.

Research decision-support prototype.
Not intended to replace qualified clinical assessment.
"""

from pathlib import Path
import json
import sys

import numpy as np


# =============================================================================
# PATHS / IMPORT SETUP
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AGENT_DIR = (
    PROJECT_ROOT
    / "scripts"
    / "agents"
)

if str(
    AGENT_DIR
) not in sys.path:

    sys.path.insert(
        0,
        str(
            AGENT_DIR
        ),
    )


# =============================================================================
# IMPORT EXISTING AGENTS
# =============================================================================

from run_neuroguard_agents import (
    build_patient_report,
    CLINICAL_REVIEW_THRESHOLD,
)

from genetic_risk_agent import (
    run_genetic_risk_agent,
)

from clinical_nlp_agent import (
    run_clinical_nlp_agent,
)

from medical_rag_agent import (
    run_medical_rag_agent,
)


# =============================================================================
# OUTPUT PATHS
# =============================================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "neuroguard_orchestrator"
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

DEFAULT_RAG_TOP_K = 5


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 110)
    print(text)
    print("=" * 110)


def safe_json_value(value):

    if isinstance(
        value,
        np.generic,
    ):

        return value.item()

    return value


def format_float(
    value,
    digits=4,
):

    if value is None:
        return "N/A"

    try:

        return f"{float(value):.{digits}f}"

    except Exception:

        return str(
            value
        )


# =============================================================================
# BUILD PATIENT-SPECIFIC RAG QUERY
# =============================================================================

def build_patient_rag_query(
    base_report,
    genetic_result,
    nlp_result,
):

    parts = []


    # =========================================================================
    # FINAL PREDICTION
    # =========================================================================

    decision = base_report[
        "decision_agent"
    ]

    final_prediction = decision.get(
        "final_prediction"
    )

    if final_prediction:

        parts.append(
            (
                f"Find medical literature relevant to "
                f"{final_prediction} and Alzheimer's disease."
            )
        )


    # =========================================================================
    # MRI EVIDENCE
    # =========================================================================

    mri = base_report[
        "mri_agent"
    ]


    if (
        mri.get(
            "status"
        )
        ==
        "OK"
    ):

        evidence = mri.get(
            "evidence",
            {},
        )


        left_volume = evidence.get(
            "left_total_volume"
        )

        right_volume = evidence.get(
            "right_total_volume"
        )

        bilateral = evidence.get(
            "bilateral_hippocampus_volume"
        )

        asymmetry = evidence.get(
            "hippocampus_asymmetry"
        )


        parts.append(
            (
                "Relevant MRI topics include hippocampal volume, "
                "hippocampal atrophy, structural MRI biomarkers, "
                "MCI and Alzheimer disease."
            )
        )


        if bilateral is not None:

            parts.append(
                (
                    f"Recorded bilateral hippocampal volume is "
                    f"{bilateral}."
                )
            )


        if (
            left_volume is not None
            and
            right_volume is not None
        ):

            parts.append(
                (
                    f"Left hippocampal volume is {left_volume} "
                    f"and right hippocampal volume is {right_volume}."
                )
            )


        if asymmetry is not None:

            parts.append(
                (
                    f"Hippocampal asymmetry is {asymmetry}."
                )
            )


    # =========================================================================
    # CLINICAL EVIDENCE
    # =========================================================================

    clinical = base_report[
        "clinical_agent"
    ]


    if (
        clinical.get(
            "status"
        )
        ==
        "OK"
    ):

        evidence = clinical.get(
            "evidence",
            {},
        )


        mmse = evidence.get(
            "MMSCORE"
        )

        cdr = evidence.get(
            "CDGLOBAL"
        )

        cdrsb = evidence.get(
            "CDRSB"
        )

        genotype = evidence.get(
            "GENOTYPE"
        )


        parts.append(
            (
                "Relevant clinical topics include MMSE, "
                "Clinical Dementia Rating, CDR Sum of Boxes, "
                "cognitive decline and dementia severity."
            )
        )


        if mmse is not None:

            parts.append(
                f"MMSE is {mmse}."
            )


        if cdr is not None:

            parts.append(
                f"CDR is {cdr}."
            )


        if cdrsb is not None:

            parts.append(
                f"CDR-SB is {cdrsb}."
            )


        if genotype:

            parts.append(
                (
                    f"Recorded APOE genotype is "
                    f"{genotype}."
                )
            )


    # =========================================================================
    # GENETIC / RISK EVIDENCE
    # =========================================================================

    if (
        genetic_result.get(
            "status"
        )
        ==
        "OK"
    ):

        risk_level = genetic_result.get(
            "risk_level"
        )

        risk_flags = genetic_result.get(
            "risk_flags",
            [],
        )


        if risk_level:

            parts.append(
                (
                    f"Genetic and medical-history risk evidence "
                    f"level is {risk_level}."
                )
            )


        if risk_flags:

            readable_flags = (
                ", ".join(
                    risk_flags
                )
            )


            parts.append(
                (
                    f"Relevant risk indicators include "
                    f"{readable_flags}."
                )
            )


    # =========================================================================
    # NLP EVIDENCE
    # =========================================================================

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

        evidence_level = nlp_result.get(
            "evidence_level"
        )


        if categories:

            readable_categories = (
                ", ".join(
                    categories
                )
            )


            parts.append(
                (
                    f"Clinical-note evidence includes "
                    f"{readable_categories}."
                )
            )


        if evidence_level:

            parts.append(
                (
                    f"Clinical-note evidence level is "
                    f"{evidence_level}."
                )
            )


    # =========================================================================
    # RETRIEVAL INSTRUCTION
    # =========================================================================

    parts.append(
        (
            "Retrieve research evidence about multimodal dementia "
            "assessment, hippocampal MRI biomarkers, APOE epsilon 4, "
            "MMSE, CDR, MCI-to-Alzheimer progression and explainable "
            "clinical decision support where relevant."
        )
    )


    return " ".join(
        parts
    )


# =============================================================================
# CROSS-AGENT CONTEXT SUMMARY
# =============================================================================

def build_cross_agent_summary(
    base_report,
    genetic_result,
    nlp_result,
    rag_result,
):

    parts = []


    decision = base_report[
        "decision_agent"
    ]


    final_prediction = decision.get(
        "final_prediction"
    )


    if final_prediction:

        parts.append(
            (
                f"The frozen NeuroGuard Decision Agent predicts "
                f"{final_prediction}."
            )
        )


    confidence = decision.get(
        "confidence"
    )


    if confidence is not None:

        parts.append(
            (
                f"Decision confidence is "
                f"{100.0 * float(confidence):.1f}%."
            )
        )


    policy_status = decision.get(
        "agreement_status"
    )


    if policy_status:

        parts.append(
            (
                f"Decision policy status is "
                f"{policy_status}."
            )
        )


    review_required = decision.get(
        "review_required"
    )


    parts.append(
        (
            f"Review required is "
            f"{review_required}."
        )
    )


    # =========================================================================
    # GENETIC SUMMARY
    # =========================================================================

    if (
        genetic_result.get(
            "status"
        )
        ==
        "OK"
    ):

        risk_level = genetic_result.get(
            "risk_level"
        )


        parts.append(
            (
                f"The Genetic/Risk Agent reports "
                f"{risk_level} risk-evidence."
            )
        )


    # =========================================================================
    # NLP SUMMARY
    # =========================================================================

    if (
        nlp_result.get(
            "status"
        )
        ==
        "OK"
    ):

        nlp_level = nlp_result.get(
            "evidence_level"
        )


        parts.append(
            (
                f"The Clinical NLP Agent reports "
                f"{nlp_level} text evidence."
            )
        )


    elif (
        nlp_result.get(
            "status"
        )
        ==
        "NO_CLINICAL_TEXT"
    ):

        parts.append(
            (
                "No free-text clinical note was supplied, so "
                "the NLP Agent did not contribute evidence."
            )
        )


    # =========================================================================
    # RAG SUMMARY
    # =========================================================================

    retrieval_count = rag_result.get(
        "retrieval_count",
        0,
    )


    parts.append(
        (
            f"The Medical Literature Agent retrieved "
            f"{retrieval_count} supporting evidence passage(s)."
        )
    )


    # =========================================================================
    # SAFETY / ROLE BOUNDARY
    # =========================================================================

    parts.append(
        (
            "Genetic, NLP and literature components provide "
            "supporting context and do not override the frozen "
            "Decision Agent prediction."
        )
    )


    return " ".join(
        parts
    )


# =============================================================================
# ORCHESTRATOR
# =============================================================================

def run_neuroguard_orchestrator(
    ptid,
    clinical_note=None,
    rag_top_k=DEFAULT_RAG_TOP_K,
):

    # =========================================================================
    # CORE FROZEN NEUROGUARD SYSTEM
    # =========================================================================

    base_report = build_patient_report(
        ptid
    )


    # =========================================================================
    # GENETIC / RISK AGENT
    # =========================================================================

    genetic_result = run_genetic_risk_agent(
        ptid
    )


    # =========================================================================
    # CLINICAL NLP AGENT
    # =========================================================================

    nlp_result = run_clinical_nlp_agent(
        clinical_note=clinical_note,
        ptid=ptid,
    )


    # =========================================================================
    # BUILD RAG QUERY
    # =========================================================================

    rag_query = build_patient_rag_query(
        base_report=base_report,
        genetic_result=genetic_result,
        nlp_result=nlp_result,
    )


    # =========================================================================
    # MEDICAL LITERATURE RAG AGENT
    # =========================================================================

    rag_result = run_medical_rag_agent(
        query=rag_query,
        ptid=ptid,
        top_k=rag_top_k,
    )


    # =========================================================================
    # FINAL ORCHESTRATOR SUMMARY
    # =========================================================================

    orchestrator_summary = build_cross_agent_summary(
        base_report=base_report,
        genetic_result=genetic_result,
        nlp_result=nlp_result,
        rag_result=rag_result,
    )


    # =========================================================================
    # UNIFIED REPORT
    # =========================================================================

    unified_report = {

        "system":
            "NeuroGuard AI",

        "system_version":
            "FYP Explainable Multimodal Multi-Agent Prototype",

        "ptid":
            ptid,

        "reference_diagnosis":
            base_report.get(
                "reference_diagnosis"
            ),

        "frozen_policy":
            {
                "clinical_review_threshold":
                    CLINICAL_REVIEW_THRESHOLD,

                "selected_using":
                    "VALIDATION split only",

                "test_tuning_allowed":
                    False,

                "prediction_authority":
                    (
                        "Frozen Decision Agent remains the "
                        "primary final prediction source."
                    ),
            },

        "core_neuroguard":
            {
                "mri_agent":
                    base_report[
                        "mri_agent"
                    ],

                "clinical_agent":
                    base_report[
                        "clinical_agent"
                    ],

                "decision_agent":
                    base_report[
                        "decision_agent"
                    ],

                "explainability_agent":
                    base_report[
                        "explainability_agent"
                    ],
            },

        "genetic_risk_agent":
            genetic_result,

        "clinical_nlp_agent":
            nlp_result,

        "medical_literature_agent":
            {
                "status":
                    rag_result.get(
                        "status"
                    ),

                "query":
                    rag_result.get(
                        "query"
                    ),

                "knowledge_base":
                    rag_result.get(
                        "knowledge_base"
                    ),

                "retrieval_count":
                    rag_result.get(
                        "retrieval_count"
                    ),

                "retrieved_evidence":
                    rag_result.get(
                        "retrieved_evidence"
                    ),

                "summary":
                    rag_result.get(
                        "summary"
                    ),

                "warning":
                    rag_result.get(
                        "warning"
                    ),
            },

        "orchestrator":
            {
                "status":
                    "OK",

                "specialist_agents":
                    [
                        "MRI_AGENT",
                        "CLINICAL_AGENT",
                        "DECISION_AGENT",
                        "EXPLAINABILITY_AGENT",
                        "GENETIC_RISK_AGENT",
                        "CLINICAL_NLP_AGENT",
                        "MEDICAL_LITERATURE_RAG_AGENT",
                    ],

                "final_prediction":
                    base_report[
                        "decision_agent"
                    ].get(
                        "final_prediction"
                    ),

                "confidence":
                    base_report[
                        "decision_agent"
                    ].get(
                        "confidence"
                    ),

                "review_required":
                    base_report[
                        "decision_agent"
                    ].get(
                        "review_required"
                    ),

                "policy_status":
                    base_report[
                        "decision_agent"
                    ].get(
                        "agreement_status"
                    ),

                "summary":
                    orchestrator_summary,

                "important_boundary":
                    (
                        "Supporting specialist agents do not "
                        "reclassify the patient after the frozen "
                        "Decision Agent has produced the validated "
                        "primary prediction."
                    ),
            },

        "disclaimer":
            (
                "Research prototype only. NeuroGuard AI is a "
                "clinical decision-support research system and "
                "is not intended to replace qualified healthcare "
                "professionals. Model explanations describe model "
                "behavior, genetic/NLP scores are heuristic evidence "
                "summaries, and retrieved literature provides "
                "supporting research context rather than an "
                "independent diagnosis."
            ),
    }


    return unified_report


# =============================================================================
# SAVE REPORT
# =============================================================================

def save_orchestrator_report(
    report,
):

    ptid = report[
        "ptid"
    ]


    output_path = (
        REPORT_DIR
        /
        f"{ptid}_neuroguard_complete_report.json"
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
            ensure_ascii=False,
        )


    return output_path


# =============================================================================
# PRINT SIMPLE EVIDENCE SOURCES
# =============================================================================

def print_rag_sources(
    rag_section,
):

    evidence = rag_section.get(
        "retrieved_evidence",
        [],
    )


    if not evidence:

        print(
            "No literature evidence retrieved."
        )

        return


    for item in evidence:

        print(
            f"[{item['rank']}] "
            f"{item['title']}"
        )


        print(
            "    Similarity:",
            f"{item['similarity']:.4f}"
        )


        print(
            "    Citation:",
            item[
                "citation"
            ]
        )


# =============================================================================
# PRINT REPORT
# =============================================================================

def print_orchestrator_report(
    report,
):

    heading(
        "NEUROGUARD AI COMPLETE MULTI-AGENT REPORT"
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


    print()


    # =========================================================================
    # CORE PREDICTION
    # =========================================================================

    print(
        "FINAL DECISION"
    )

    print(
        "-" * 110
    )


    orchestrator = report[
        "orchestrator"
    ]


    print(
        "Prediction:",
        orchestrator[
            "final_prediction"
        ]
    )


    print(
        "Confidence:",
        (
            f"{100.0 * orchestrator['confidence']:.1f}%"
            if orchestrator[
                "confidence"
            ]
            is not None
            else "N/A"
        )
    )


    print(
        "Policy status:",
        orchestrator[
            "policy_status"
        ]
    )


    print(
        "Review required:",
        orchestrator[
            "review_required"
        ]
    )


    print()


    # =========================================================================
    # MRI
    # =========================================================================

    print(
        "MRI AGENT"
    )

    print(
        "-" * 110
    )


    mri = report[
        "core_neuroguard"
    ][
        "mri_agent"
    ]


    print(
        "Prediction:",
        mri.get(
            "prediction"
        )
    )


    print(
        "Confidence:",
        (
            f"{100.0 * mri['confidence']:.1f}%"
            if mri.get(
                "confidence"
            )
            is not None
            else "N/A"
        )
    )


    print()


    # =========================================================================
    # CLINICAL
    # =========================================================================

    print(
        "CLINICAL AGENT"
    )

    print(
        "-" * 110
    )


    clinical = report[
        "core_neuroguard"
    ][
        "clinical_agent"
    ]


    print(
        "Prediction:",
        clinical.get(
            "prediction"
        )
    )


    print(
        "Confidence:",
        (
            f"{100.0 * clinical['confidence']:.1f}%"
            if clinical.get(
                "confidence"
            )
            is not None
            else "N/A"
        )
    )


    print()


    # =========================================================================
    # GENETIC / RISK
    # =========================================================================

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
        "Status:",
        genetic.get(
            "status"
        )
    )


    print(
        "Risk evidence level:",
        genetic.get(
            "risk_level"
        )
    )


    print(
        "Risk evidence score:",
        genetic.get(
            "risk_score"
        )
    )


    print(
        "Flags:",
        (
            ", ".join(
                genetic.get(
                    "risk_flags",
                    [],
                )
            )
            if genetic.get(
                "risk_flags"
            )
            else "None"
        )
    )


    print()


    # =========================================================================
    # NLP
    # =========================================================================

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
        nlp.get(
            "status"
        )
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


    print(
        "Positive categories:",
        (
            ", ".join(
                nlp.get(
                    "positive_categories",
                    [],
                )
            )
            if nlp.get(
                "positive_categories"
            )
            else "None"
        )
    )


    print()


    # =========================================================================
    # EXPLAINABILITY
    # =========================================================================

    print(
        "EXPLAINABILITY AGENT"
    )

    print(
        "-" * 110
    )


    xai = report[
        "core_neuroguard"
    ][
        "explainability_agent"
    ]


    print(
        "Status:",
        xai.get(
            "status"
        )
    )


    print(
        "Combined explanation:"
    )


    print(
        xai.get(
            "combined_explanation"
        )
    )


    print()


    # =========================================================================
    # RAG
    # =========================================================================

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
        rag.get(
            "status"
        )
    )


    print(
        "Evidence retrieved:",
        rag.get(
            "retrieval_count"
        )
    )


    print()


    print(
        "Retrieved sources:"
    )


    print_rag_sources(
        rag
    )


    print()


    # =========================================================================
    # ORCHESTRATOR
    # =========================================================================

    print(
        "FINAL ORCHESTRATOR SUMMARY"
    )

    print(
        "-" * 110
    )


    print(
        orchestrator[
            "summary"
        ]
    )


    print()


    print(
        "IMPORTANT:"
    )


    print(
        orchestrator[
            "important_boundary"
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
# CLI
# =============================================================================

def main():

    heading(
        "NEUROGUARD AI FINAL MULTI-AGENT ORCHESTRATOR"
    )


    if len(
        sys.argv
    ) < 2:

        print(
            "Usage:"
        )


        print(
            (
                "python scripts\\agents\\"
                "run_neuroguard_orchestrator.py <PTID>"
            )
        )


        print()


        print(
            "Example:"
        )


        print(
            (
                "python scripts\\agents\\"
                "run_neuroguard_orchestrator.py DEMO_SUBJECT_002"
            )
        )


        return


    ptid = sys.argv[
        1
    ]


    print(
        "PTID:",
        ptid
    )


    print()


    print(
        "Optional clinical note:"
    )


    print(
        (
            "Press ENTER with no text if no free-text "
            "clinical note is available."
        )
    )


    print()


    clinical_note = input(
        "Clinical note: "
    ).strip()


    if not clinical_note:

        clinical_note = None


    report = run_neuroguard_orchestrator(
        ptid=ptid,
        clinical_note=clinical_note,
    )


    print_orchestrator_report(
        report
    )


    output_path = save_orchestrator_report(
        report
    )


    heading(
        "COMPLETE REPORT SAVED"
    )


    print(
        output_path
    )


    print()


    print(
        "NeuroGuard AI final multi-agent orchestration complete!"
    )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":

    main()