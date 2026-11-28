"""
clinical_nlp_agent.py

NEUROGUARD AI - CLINICAL NLP AGENT
==================================

Purpose
-------
Analyze short clinical text notes and extract structured
dementia-related evidence for NeuroGuard AI.

This implementation is designed for the FYP prototype.

It does NOT claim to be a separately trained clinical BERT model.
Instead, it uses:
- text normalization
- clinically meaningful keyword / phrase groups
- local negation-aware evidence detection
- explicit protective / normal evidence detection
- simple interpretable evidence scoring
- structured symptom extraction
- human-readable summaries

IMPORTANT
---------
Research decision-support prototype only.

The evidence score is heuristic and interpretable.
It is NOT a diagnostic probability.
"""

from pathlib import Path
import json
import re
import sys


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "neuroguard_agents"
    / "clinical_nlp_agent"
)

REPORT_DIR = OUTPUT_DIR / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

CATEGORY_WEIGHTS = {
    "MEMORY_IMPAIRMENT": 2.0,
    "COGNITIVE_EXECUTIVE_DIFFICULTY": 1.5,
    "ORIENTATION_CONFUSION": 1.5,
    "LANGUAGE_DIFFICULTY": 1.0,
    "FUNCTIONAL_DECLINE": 2.0,
    "BEHAVIORAL_PSYCHIATRIC": 0.75,
    "NEUROLOGICAL_SYMPTOMS": 0.75,
    "FAMILY_HISTORY": 0.75,
    "PROGRESSION": 1.0,
    "NORMAL_PROTECTIVE": -1.0,
}


# =============================================================================
# POSITIVE / ABNORMAL EVIDENCE PATTERNS
# =============================================================================

CATEGORY_PATTERNS = {

    "MEMORY_IMPAIRMENT": [
        r"\bmemory loss\b",
        r"\bmemory decline\b",
        r"\bpoor memory\b",
        r"\bforgetful\b",
        r"\bforgetfulness\b",
        r"\bforgets\b",
        r"\bforgetting\b",
        r"\bshort[- ]term memory\b",
        r"\bmemory problem\b",
        r"\bmemory problems\b",
        r"\bmemory impairment\b",
        r"\bmemory difficulty\b",
        r"\bmemory complaints\b",
    ],

    "COGNITIVE_EXECUTIVE_DIFFICULTY": [
        r"\bcognitive decline\b",
        r"\bcognitive impairment\b",
        r"\bexecutive dysfunction\b",
        r"\bexecutive difficulty\b",
        r"\bpoor judgment\b",
        r"\bproblem solving difficulty\b",
        r"\bdifficulty planning\b",
        r"\bdifficulty concentrating\b",
        r"\bconcentration problems\b",
        r"\battention problems\b",
        r"\bslowed thinking\b",
    ],

    "ORIENTATION_CONFUSION": [
        r"\bconfusion\b",
        r"\bconfused\b",
        r"\bdisorientation\b",
        r"\bdisoriented\b",
        r"\blost in familiar\b",
        r"\bgets lost\b",
        r"\bwrong date\b",
        r"\bwrong day\b",
        r"\bnot oriented\b",
        r"\borientation difficulty\b",
    ],

    "LANGUAGE_DIFFICULTY": [
        r"\bword finding\b",
        r"\bword-finding\b",
        r"\blanguage difficulty\b",
        r"\bspeech difficulty\b",
        r"\bdifficulty naming\b",
        r"\bdifficulty communicating\b",
        r"\btrouble finding words\b",
        r"\baphasia\b",
    ],

    "FUNCTIONAL_DECLINE": [
        r"\bdifficulty managing finances\b",
        r"\bcannot manage finances\b",
        r"\bunable to manage finances\b",
        r"\bneeds help with finances\b",
        r"\bdifficulty cooking\b",
        r"\bunable to cook independently\b",
        r"\bdifficulty shopping\b",
        r"\bunable to shop independently\b",
        r"\bdifficulty dressing\b",
        r"\bneeds help dressing\b",
        r"\bdifficulty bathing\b",
        r"\bneeds help bathing\b",
        r"\bdifficulty driving\b",
        r"\bunable to drive\b",
        r"\bneeds assistance\b",
        r"\brequires assistance\b",
        r"\bneeds help with (?:daily )?activities\b",
        r"\brequires help with (?:daily )?activities\b",
        r"\bdifficulty (?:with )?activities of daily living\b",
        r"\bimpaired activities of daily living\b",
        r"\bfunctional decline\b",
        r"\bloss of independence\b",
        r"\blost independence\b",
        r"\bdependent on family\b",
        r"\bdependent for daily activities\b",
        r"\bdependent in daily activities\b",
    ],

    "BEHAVIORAL_PSYCHIATRIC": [
        r"\bdepression\b",
        r"\bdepressed\b",
        r"\banxiety\b",
        r"\banxious\b",
        r"\bagitation\b",
        r"\bagitated\b",
        r"\bapathy\b",
        r"\bpersonality change\b",
        r"\bbehavioral change\b",
        r"\bhallucination\b",
        r"\bhallucinations\b",
    ],

    "NEUROLOGICAL_SYMPTOMS": [
        r"\btremor\b",
        r"\bgait difficulty\b",
        r"\bbalance problem\b",
        r"\bbalance problems\b",
        r"\bfalls\b",
        r"\bseizure\b",
        r"\bseizures\b",
        r"\bhead injury\b",
        r"\bstroke\b",
        r"\bneurological history\b",
    ],

    "FAMILY_HISTORY": [
        r"\bfamily history of dementia\b",
        r"\bfamily history of alzheimer(?:'s)?\b",
        r"\bmother had dementia\b",
        r"\bfather had dementia\b",
        r"\bsibling had dementia\b",
        r"\bmother had alzheimer(?:'s)?\b",
        r"\bfather had alzheimer(?:'s)?\b",
        r"\bsibling had alzheimer(?:'s)?\b",
    ],

    "PROGRESSION": [
        r"\bprogressive\b",
        r"\bworsening\b",
        r"\bgetting worse\b",
        r"\bdeclining\b",
        r"\bover the last year\b",
        r"\bover the past year\b",
        r"\bover the last months\b",
        r"\bover the past months\b",
        r"\bgradual decline\b",
        r"\bprogressive decline\b",
    ],
}


# =============================================================================
# PROTECTIVE / NORMAL PATTERNS
# =============================================================================
#
# IMPORTANT:
# These patterns are already protective statements.
# They should NOT be passed through the normal abnormal-evidence
# negation detector.
#
# Example:
# "no confusion" is directly protective evidence.
# "fully independent" is directly protective evidence.
#

PROTECTIVE_PATTERNS = [
    r"\bno memory complaints\b",
    r"\bno memory problems\b",
    r"\bno memory loss\b",
    r"\bmemory intact\b",
    r"\bmemory is intact\b",
    r"\bcognition intact\b",
    r"\bcognition is intact\b",
    r"\bno cognitive decline\b",
    r"\bno cognitive impairment\b",
    r"\bno confusion\b",
    r"\bnot confused\b",
    r"\bno disorientation\b",
    r"\bfully independent\b",
    r"\bremains fully independent\b",
    r"\bindependent in daily activities\b",
    r"\bindependent in activities of daily living\b",
    r"\bindependent with activities of daily living\b",
    r"\boriented to time and place\b",
    r"\boriented to person, place and time\b",
    r"\boriented to person place and time\b",
    r"\boriented x3\b",
    r"\boriented x4\b",
]


NEGATION_TERMS = [
    "no",
    "not",
    "denies",
    "denied",
    "without",
    "never",
    "negative for",
]


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):
    print()
    print("=" * 100)
    print(text)
    print("=" * 100)


def normalize_text(text):

    if text is None:
        return ""

    text = str(text).lower()

    text = text.replace("\n", " ")
    text = text.replace("\t", " ")

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def sentence_split(text):

    # Split not only on punctuation but also on common clause boundaries.
    # This helps prevent a negation in one clause from incorrectly
    # affecting another clause.

    parts = re.split(
        r"(?<=[.!?;])\s+|\s+(?:but|however|although|though)\s+",
        text,
        flags=re.IGNORECASE,
    )

    return [
        part.strip(" ,")
        for part in parts
        if part.strip(" ,")
    ]


def has_negation_before(sentence, match_start):

    """
    Detect a LOCAL negation immediately before a matched abnormal phrase.

    The previous implementation looked back 45 characters. That was too
    broad and allowed a 'no' belonging to an earlier phrase to negate
    unrelated later phrases.

    Here we inspect only a short token window before the match.
    """

    prefix = sentence[:match_start].lower()

    # Do not cross strong punctuation/clause boundaries.
    prefix = re.split(
        r"[.;!?]",
        prefix,
    )[-1]

    # Take only the final few words immediately before the match.
    words = re.findall(
        r"\b[\w'-]+\b",
        prefix,
    )

    local_words = words[-5:]

    local_prefix = " ".join(
        local_words
    )

    # Multi-word negation first.
    if re.search(
        r"\bnegative for\b",
        local_prefix,
    ):
        return True

    # Single-word negations.
    for negation in [
        "no",
        "not",
        "denies",
        "denied",
        "without",
        "never",
    ]:

        if re.search(
            rf"\b{re.escape(negation)}\b",
            local_prefix,
        ):
            return True

    return False


def classify_evidence_score(score):

    if score <= 0:
        return "MINIMAL"

    if score < 2.5:
        return "MILD"

    if score < 5.0:
        return "MODERATE"

    if score < 8.0:
        return "ELEVATED"

    return "HIGH"


# =============================================================================
# ABNORMAL EVIDENCE EXTRACTION
# =============================================================================

def extract_abnormal_category(
    category,
    patterns,
    sentences,
):

    matches = []

    positive_count = 0
    negated_count = 0

    for sentence in sentences:

        for pattern in patterns:

            for match in re.finditer(
                pattern,
                sentence,
                flags=re.IGNORECASE,
            ):

                negated = has_negation_before(
                    sentence,
                    match.start(),
                )

                matched_text = match.group(0)

                matches.append(
                    {
                        "matched_text": matched_text,
                        "sentence": sentence,
                        "negated": bool(negated),
                    }
                )

                if negated:
                    negated_count += 1
                else:
                    positive_count += 1

    present = positive_count > 0

    weight = CATEGORY_WEIGHTS[
        category
    ]

    return {
        "present": bool(present),
        "positive_matches": positive_count,
        "negated_matches": negated_count,
        "weight": float(weight) if present else 0.0,
        "matches": matches,
    }


# =============================================================================
# PROTECTIVE EVIDENCE EXTRACTION
# =============================================================================

def extract_protective_evidence(
    sentences,
):

    matches = []

    for sentence in sentences:

        for pattern in PROTECTIVE_PATTERNS:

            for match in re.finditer(
                pattern,
                sentence,
                flags=re.IGNORECASE,
            ):

                matches.append(
                    {
                        "matched_text":
                            match.group(0),

                        "sentence":
                            sentence,

                        # Protective phrases are intentionally
                        # recognized as complete concepts.
                        "negated":
                            False,
                    }
                )

    present = len(matches) > 0

    return {
        "present":
            bool(present),

        "positive_matches":
            len(matches),

        "negated_matches":
            0,

        "weight":
            (
                float(
                    CATEGORY_WEIGHTS[
                        "NORMAL_PROTECTIVE"
                    ]
                )
                if present
                else 0.0
            ),

        "matches":
            matches,
    }


# =============================================================================
# NLP EXTRACTION
# =============================================================================

def extract_evidence(
    clinical_note,
):

    normalized = normalize_text(
        clinical_note
    )

    sentences = sentence_split(
        normalized
    )

    findings = {}

    total_score = 0.0

    positive_categories = []

    # -------------------------------------------------------------------------
    # Abnormal / risk evidence
    # -------------------------------------------------------------------------

    for category, patterns in CATEGORY_PATTERNS.items():

        category_result = extract_abnormal_category(
            category,
            patterns,
            sentences,
        )

        findings[
            category
        ] = category_result

        if category_result[
            "present"
        ]:

            total_score += CATEGORY_WEIGHTS[
                category
            ]

            positive_categories.append(
                category
            )

    # -------------------------------------------------------------------------
    # Protective / normal evidence
    # -------------------------------------------------------------------------

    protective_result = extract_protective_evidence(
        sentences
    )

    findings[
        "NORMAL_PROTECTIVE"
    ] = protective_result

    if protective_result[
        "present"
    ]:

        total_score += CATEGORY_WEIGHTS[
            "NORMAL_PROTECTIVE"
        ]

    # Do not allow protective evidence to create a negative
    # "dementia evidence score".
    #
    # A normal note therefore becomes 0.0 / MINIMAL rather
    # than -1.0.
    total_score = max(
        0.0,
        total_score,
    )

    evidence_level = classify_evidence_score(
        total_score
    )

    return {
        "normalized_text":
            normalized,

        "findings":
            findings,

        "positive_categories":
            positive_categories,

        "evidence_score":
            float(total_score),

        "evidence_level":
            evidence_level,
    }


# =============================================================================
# HUMAN-READABLE SUMMARY
# =============================================================================

def create_summary(
    extraction,
):

    findings = extraction[
        "findings"
    ]

    phrases = []

    if findings[
        "MEMORY_IMPAIRMENT"
    ][
        "present"
    ]:

        phrases.append(
            "memory impairment"
        )

    if findings[
        "COGNITIVE_EXECUTIVE_DIFFICULTY"
    ][
        "present"
    ]:

        phrases.append(
            "cognitive or executive difficulty"
        )

    if findings[
        "ORIENTATION_CONFUSION"
    ][
        "present"
    ]:

        phrases.append(
            "confusion or orientation difficulty"
        )

    if findings[
        "LANGUAGE_DIFFICULTY"
    ][
        "present"
    ]:

        phrases.append(
            "language difficulty"
        )

    if findings[
        "FUNCTIONAL_DECLINE"
    ][
        "present"
    ]:

        phrases.append(
            "functional decline"
        )

    if findings[
        "BEHAVIORAL_PSYCHIATRIC"
    ][
        "present"
    ]:

        phrases.append(
            "behavioral or psychiatric symptoms"
        )

    if findings[
        "NEUROLOGICAL_SYMPTOMS"
    ][
        "present"
    ]:

        phrases.append(
            "neurological-history evidence"
        )

    if findings[
        "FAMILY_HISTORY"
    ][
        "present"
    ]:

        phrases.append(
            "dementia-related family history"
        )

    if findings[
        "PROGRESSION"
    ][
        "present"
    ]:

        phrases.append(
            "progressive or worsening symptoms"
        )

    protective_present = findings[
        "NORMAL_PROTECTIVE"
    ][
        "present"
    ]

    if phrases:

        evidence_text = (
            "The clinical note contains evidence related to "
            + ", ".join(phrases)
            + "."
        )

    else:

        evidence_text = (
            "No major positive dementia-related symptom category "
            "was identified in the supplied clinical note."
        )

    if protective_present:

        protective_text = (
            "The note contains explicit language describing intact "
            "or normal cognitive/functional findings."
        )

    else:

        protective_text = ""

    level = extraction[
        "evidence_level"
    ]

    score = extraction[
        "evidence_score"
    ]

    final_text = (
        f"{evidence_text} "
        f"{protective_text} "
        f"The NLP Agent assigns a heuristic text-evidence "
        f"level of {level} with score {score:.2f}. "
        "This score summarizes detected wording and is not "
        "a diagnostic probability."
    )

    return re.sub(
        r"\s+",
        " ",
        final_text,
    ).strip()


# =============================================================================
# MAIN AGENT
# =============================================================================

def run_clinical_nlp_agent(
    clinical_note,
    ptid=None,
):

    normalized = normalize_text(
        clinical_note
    )

    if not normalized:

        return {
            "status":
                "NO_CLINICAL_TEXT",

            "ptid":
                ptid,

            "clinical_note":
                clinical_note,

            "evidence_score":
                None,

            "evidence_level":
                None,

            "positive_categories":
                [],

            "findings":
                None,

            "summary":
                (
                    "No clinical text was provided for NLP analysis."
                ),

            "warning":
                (
                    "Clinical NLP analysis was not performed."
                ),
        }

    extraction = extract_evidence(
        clinical_note
    )

    summary = create_summary(
        extraction
    )

    return {
        "status":
            "OK",

        "ptid":
            ptid,

        "clinical_note":
            clinical_note,

        "normalized_note":
            extraction[
                "normalized_text"
            ],

        "evidence_score":
            extraction[
                "evidence_score"
            ],

        "evidence_level":
            extraction[
                "evidence_level"
            ],

        "positive_categories":
            extraction[
                "positive_categories"
            ],

        "findings":
            extraction[
                "findings"
            ],

        "summary":
            summary,

        "method":
            (
                "Local-negation-aware keyword and phrase extraction "
                "with explicit protective/normal evidence detection "
                "for dementia-related clinical-note evidence."
            ),

        "warning":
            (
                "The NLP evidence score is an interpretable "
                "research heuristic. It is not a validated "
                "diagnostic probability and does not replace "
                "clinical assessment."
            ),
    }


# =============================================================================
# SAVE REPORT
# =============================================================================

def save_nlp_report(
    result,
):

    if result[
        "ptid"
    ]:

        filename = (
            f"{result['ptid']}_clinical_nlp_report.json"
        )

    else:

        filename = (
            "clinical_nlp_report.json"
        )

    path = (
        REPORT_DIR
        /
        filename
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

def print_nlp_report(
    result,
):

    heading(
        "NEUROGUARD CLINICAL NLP AGENT REPORT"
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
        "CLINICAL NOTE"
    )

    print(
        "-" * 100
    )

    print(
        result[
            "clinical_note"
        ]
    )

    print()

    print(
        "NLP EVIDENCE SUMMARY"
    )

    print(
        "-" * 100
    )

    print(
        "Evidence score:",
        result[
            "evidence_score"
        ]
    )

    print(
        "Evidence level:",
        result[
            "evidence_level"
        ]
    )

    print(
        "Positive categories:",
        (
            ", ".join(
                result[
                    "positive_categories"
                ]
            )
            if result[
                "positive_categories"
            ]
            else "None"
        )
    )

    print()

    print(
        "DETECTED FINDINGS"
    )

    print(
        "-" * 100
    )

    for category, data in result[
        "findings"
    ].items():

        if not data[
            "matches"
        ]:

            continue

        print(
            category
        )

        print(
            "  Present:",
            data[
                "present"
            ]
        )

        print(
            "  Positive matches:",
            data[
                "positive_matches"
            ]
        )

        print(
            "  Negated matches:",
            data[
                "negated_matches"
            ]
        )

        for item in data[
            "matches"
        ]:

            print(
                "   -",
                item[
                    "matched_text"
                ],
                "| Negated=",
                item[
                    "negated"
                ],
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
# CLI
# =============================================================================

def main():

    heading(
        "NEUROGUARD AI CLINICAL NLP AGENT"
    )

    ptid = None

    if len(
        sys.argv
    ) >= 2:

        ptid = sys.argv[
            1
        ]

    print(
        "Enter a short clinical note."
    )

    print(
        "Press ENTER when finished."
    )

    print()

    clinical_note = input(
        "Clinical note: "
    )

    result = run_clinical_nlp_agent(
        clinical_note,
        ptid=ptid,
    )

    print_nlp_report(
        result
    )

    if result[
        "status"
    ] == "OK":

        output_path = save_nlp_report(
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
        "Clinical NLP Agent complete."
    )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    main()