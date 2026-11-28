"""
build_initial_medical_knowledge_base.py

NEUROGUARD AI - INITIAL MEDICAL KNOWLEDGE BASE BUILDER
======================================================

Purpose
-------
Create a small, curated local medical-literature knowledge base
for the NeuroGuard RAG Agent.

IMPORTANT
---------
The documents created here are NOT fabricated research papers.

Each JSON file contains:
- real paper title
- authors
- publication year
- DOI / source URL where available
- concise evidence summary derived from the actual paper
- topic tags

The summaries are intentionally short and conservative.

They are designed for retrieval support, NOT as substitutes for
reading the original papers.

Knowledge-base folder
---------------------
data/knowledge_base/medical_literature/
"""

from pathlib import Path
import json


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

KNOWLEDGE_BASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "medical_literature"
)

KNOWLEDGE_BASE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# CURATED REAL MEDICAL SOURCES
# =============================================================================

DOCUMENTS = [

    # =========================================================================
    # 1. MULTIMODAL MCI -> AD CONVERSION
    # =========================================================================

    {
        "filename":
            "01_multimodal_dementia_conversion_2024.json",

        "title":
            (
                "A multimodal machine learning model for predicting "
                "dementia conversion in Alzheimer's disease"
            ),

        "authors": [
            "Min-Woo Lee",
            "Hye Weon Kim",
            "Yeong Sim Choe",
            "Hyeon Sik Yang",
            "Jiyeon Lee",
            "Hyunji Lee",
            "Jung Hyeon Yong",
            "Donghyeon Kim",
            "Minho Lee",
            "Dong Woo Kang",
            "So Yeon Jeon",
            "Sang Joon Son",
            "Young-Min Lee",
            "Hyug-Gi Kim",
            "Regina E. Y. Kim",
            "Hyun Kook Lim",
        ],

        "year":
            2024,

        "journal":
            "Scientific Reports",

        "doi":
            "10.1038/s41598-024-60134-2",

        "url":
            (
                "https://www.nature.com/articles/"
                "s41598-024-60134-2"
            ),

        "source_type":
            "peer_reviewed_article",

        "topics": [
            "Alzheimer disease",
            "MCI conversion",
            "multimodal learning",
            "MRI",
            "APOE4",
            "MMSE",
            "CDR",
            "gradient boosting",
            "ADNI",
        ],

        "text":
            (
                "This 2024 Scientific Reports study investigated "
                "prediction of conversion from mild cognitive "
                "impairment to Alzheimer's disease using multimodal "
                "machine learning. The study included 196 participants "
                "from four hospitals and the Alzheimer's Disease "
                "Neuroimaging Initiative, with 47 participants "
                "progressing from MCI to AD during four years of "
                "follow-up. The investigators combined demographic "
                "characteristics with imaging-derived variables from "
                "T1-weighted MRI, T2-FLAIR MRI and amyloid PET. "
                "Clinical and demographic variables included age, sex, "
                "Mini-Mental State Examination score, APOE epsilon-4 "
                "status and Clinical Dementia Rating. Regional brain "
                "volumes, hippocampal occupancy measures and PET "
                "features were also examined. Gradient boosting was "
                "reported as the most stable machine-learning model in "
                "their model-selection experiments. Adding imaging "
                "features to demographic and clinical information "
                "improved model performance compared with demographic "
                "information alone. The authors conclude that combining "
                "multiple patient-data modalities can provide useful "
                "information for predicting MCI-to-AD conversion and "
                "support early diagnosis and treatment planning."
            ),
    },


    # =========================================================================
    # 2. HIPPOCAMPAL VOLUME / MRI
    # =========================================================================

    {
        "filename":
            "02_hippocampal_volume_mri_meta_analysis_2023.json",

        "title":
            (
                "MRI measurements of brain hippocampus volume in "
                "relation to mild cognitive impairment and Alzheimer "
                "disease: A systematic review and meta-analysis"
            ),

        "authors": [
            "Gaofeng Rao",
            "Hui Gao",
            "Xiaoyang Wang",
            "Jinchao Zhang",
        ],

        "year":
            2023,

        "journal":
            "Medicine",

        "doi":
            "10.1097/MD.0000000000034997",

        "url":
            (
                "https://pmc.ncbi.nlm.nih.gov/articles/"
                "PMC10489245/"
            ),

        "source_type":
            "systematic_review_meta_analysis",

        "topics": [
            "hippocampus",
            "hippocampal volume",
            "MRI",
            "MCI",
            "Alzheimer disease",
            "atrophy",
            "neuroimaging biomarker",
        ],

        "text":
            (
                "This systematic review and meta-analysis examined "
                "MRI-measured hippocampal volume in healthy controls, "
                "people with mild cognitive impairment and people with "
                "Alzheimer disease. Ten studies were included, "
                "representing more than one thousand participants. "
                "The analysis reported that smaller hippocampal volume "
                "was associated with greater cognitive impairment and "
                "Alzheimer disease. Both left and right hippocampal "
                "volume showed associations with MCI or AD in several "
                "analyses, although the strength of the relationship "
                "varied according to the MRI volume-correction method. "
                "The authors concluded that hippocampal shrinkage is "
                "closely related to MCI and Alzheimer disease and that "
                "MRI measurement of hippocampal volume can provide "
                "useful auxiliary information for assessment and "
                "prognosis. The paper also emphasizes methodological "
                "limitations and notes that hippocampal volume should "
                "not be treated as a standalone diagnostic marker."
            ),
    },


    # =========================================================================
    # 3. STRUCTURAL MRI EARLY DIAGNOSIS LIMITATIONS
    # =========================================================================

    {
        "filename":
            "03_structural_mri_early_diagnosis_review.json",

        "title":
            (
                "Structural magnetic resonance imaging for the early "
                "diagnosis of dementia due to Alzheimer's disease in "
                "people with mild cognitive impairment"
            ),

        "authors": [
            "Cochrane review authors",
        ],

        "year":
            2020,

        "journal":
            "Cochrane Database / systematic review",

        "doi":
            None,

        "url":
            (
                "https://pmc.ncbi.nlm.nih.gov/articles/"
                "PMC7059964/"
            ),

        "source_type":
            "systematic_review",

        "topics": [
            "MRI",
            "MCI",
            "Alzheimer disease",
            "early diagnosis",
            "hippocampus",
            "diagnostic accuracy",
            "limitations",
        ],

        "text":
            (
                "This systematic review assessed structural MRI for "
                "predicting Alzheimer's dementia in people with mild "
                "cognitive impairment. Thirty-three studies involving "
                "3935 participants with MCI were included. Hippocampal "
                "volume was the most frequently measured brain region. "
                "The review found that structural MRI provides useful "
                "information about brain atrophy but is not sufficiently "
                "accurate on its own to determine which individual MCI "
                "patients will progress to Alzheimer's dementia. The "
                "findings support using MRI as one component of a "
                "broader clinical assessment rather than as a standalone "
                "diagnostic test. This is relevant to multimodal "
                "decision-support systems because it highlights the "
                "limitations of relying exclusively on imaging evidence."
            ),
    },


    # =========================================================================
    # 4. CDR-SB
    # =========================================================================

    {
        "filename":
            "04_cdr_sum_of_boxes_2013.json",

        "title":
            (
                "Rationale for use of the Clinical Dementia Rating "
                "Sum of Boxes as a primary outcome measure for "
                "Alzheimer's disease clinical trials"
            ),

        "authors": [
            "Jesse M. Cedarbaum",
            "Mark Jaros",
            "Chito Hernandez",
            "Nicola Coley",
            "Sandrine Andrieu",
            "Michael Grundman",
            "Bruno Vellas",
            "Alzheimer's Disease Neuroimaging Initiative",
        ],

        "year":
            2013,

        "journal":
            "Alzheimer's & Dementia",

        "doi":
            "10.1016/j.jalz.2011.11.002",

        "url":
            (
                "https://pubmed.ncbi.nlm.nih.gov/22658286/"
            ),

        "source_type":
            "peer_reviewed_article",

        "topics": [
            "CDR-SB",
            "Clinical Dementia Rating",
            "Alzheimer disease",
            "clinical severity",
            "ADNI",
            "cognitive assessment",
            "functional assessment",
        ],

        "text":
            (
                "This study used Alzheimer's Disease Neuroimaging "
                "Initiative data to examine the Clinical Dementia "
                "Rating Sum of Boxes as an outcome measure across "
                "stages of Alzheimer disease. The authors assessed "
                "psychometric characteristics including internal "
                "consistency, validity and responsiveness over time. "
                "The CDR-SB combines information across cognitive and "
                "functional domains and is widely used to characterize "
                "dementia severity. The paper supports the use of "
                "CDR-SB as a clinically meaningful measure in early "
                "and mild Alzheimer disease as well as later disease "
                "stages. CDR-SB should be interpreted as part of a "
                "clinical assessment rather than as an isolated "
                "automated diagnosis."
            ),
    },


    # =========================================================================
    # 5. MMSE AND CDR-SB RELATIONSHIP
    # =========================================================================

    {
        "filename":
            "05_mmse_cdr_mapping_2025.json",

        "title":
            (
                "Extension and external validation of mapping between "
                "the Mini-Mental State Examination and the Clinical "
                "Dementia Rating scale in patients with Alzheimer's "
                "disease"
            ),

        "authors": [
            "Niels Juul Brogaard",
            "Julie Hviid Hahn-Pedersen",
            "Jens Gundgaard",
            "Pepa Polavieja",
            "Benjamin D. Bray",
            "Mei Sum Chan",
            "Men Hoang",
            "Dominic Trepel",
        ],

        "year":
            2025,

        "journal":
            "Alzheimer's & Dementia",

        "doi":
            "10.1002/alz.70163",

        "url":
            (
                "https://pubmed.ncbi.nlm.nih.gov/40538019/"
            ),

        "source_type":
            "peer_reviewed_article",

        "topics": [
            "MMSE",
            "CDR-SB",
            "Clinical Dementia Rating",
            "Alzheimer disease",
            "cognitive assessment",
            "disease severity",
        ],

        "text":
            (
                "This study examined the relationship between "
                "Mini-Mental State Examination scores and Clinical "
                "Dementia Rating Sum of Boxes scores in patients with "
                "Alzheimer disease. The researchers extended and "
                "externally validated a mapping between MMSE and CDR-SB "
                "using data from the National Alzheimer's Coordinating "
                "Center. The mapping performed particularly well in "
                "earlier clinical stages, although the authors advise "
                "caution in more severe dementia. The study supports "
                "the idea that MMSE and CDR-SB both provide clinically "
                "meaningful information about Alzheimer disease "
                "severity while measuring overlapping but not identical "
                "aspects of cognitive and functional impairment."
            ),
    },


    # =========================================================================
    # 6. EXPLAINABLE AI
    # =========================================================================

    {
        "filename":
            "06_xai_alzheimer_neuroimaging_review.json",

        "title":
            (
                "Explainable Artificial Intelligence in Neuroimaging "
                "of Alzheimer's Disease"
            ),

        "authors": [
            "Review authors",
        ],

        "year":
            2025,

        "journal":
            "Review article",

        "doi":
            None,

        "url":
            (
                "https://pmc.ncbi.nlm.nih.gov/articles/"
                "PMC11899653/"
            ),

        "source_type":
            "review",

        "topics": [
            "explainable AI",
            "XAI",
            "Alzheimer disease",
            "MRI",
            "neuroimaging",
            "Grad-CAM",
            "SHAP",
            "LIME",
            "interpretability",
        ],

        "text":
            (
                "This review discusses explainable artificial "
                "intelligence in Alzheimer's disease neuroimaging. "
                "The authors describe the clinical limitation of "
                "black-box machine-learning and deep-learning models "
                "and review techniques including SHAP, LIME, Grad-CAM "
                "and layer-wise relevance propagation. These methods "
                "can help identify which image regions or model features "
                "contribute to predictions and can improve transparency "
                "for clinicians. The review notes applications involving "
                "MRI and PET imaging, biomarker identification and "
                "disease-stage classification. It also emphasizes that "
                "explanations need careful validation and should not be "
                "interpreted as causal medical evidence simply because "
                "a model assigns importance to a region or feature."
            ),
    },


    # =========================================================================
    # 7. APOE + HIPPOCAMPAL ATROPHY
    # =========================================================================

    {
        "filename":
            "07_apoe4_hippocampal_atrophy_review.json",

        "title":
            (
                "APOE epsilon-4-associated hippocampal atrophy "
                "trajectories across the Alzheimer's disease continuum: "
                "a systematic review, meta-analysis, and longitudinal "
                "validation"
            ),

        "authors": [
            "Systematic review authors",
        ],

        "year":
            2025,

        "journal":
            "Systematic review and longitudinal analysis",

        "doi":
            None,

        "url":
            (
                "https://pmc.ncbi.nlm.nih.gov/articles/"
                "PMC12706602/"
            ),

        "source_type":
            "systematic_review_meta_analysis",

        "topics": [
            "APOE epsilon 4",
            "APOE4",
            "genetic risk",
            "hippocampus",
            "hippocampal atrophy",
            "Alzheimer disease",
            "ADNI",
            "neurodegeneration",
        ],

        "text":
            (
                "This systematic review, meta-analysis and longitudinal "
                "validation study examined associations between APOE "
                "epsilon-4 and hippocampal atrophy across the Alzheimer "
                "disease continuum. The meta-analysis reported greater "
                "hippocampal atrophy among APOE epsilon-4 carriers, "
                "although results across studies were heterogeneous. "
                "Longitudinal analyses suggested that the effect of "
                "APOE epsilon-4 on hippocampal decline may depend on "
                "underlying Alzheimer pathology and may show a gene-dose "
                "relationship. The study supports treating APOE "
                "epsilon-4 as a risk-related biological factor rather "
                "than as a standalone diagnosis. Genetic findings are "
                "most appropriately interpreted alongside biomarkers, "
                "imaging and clinical information."
            ),
    },
]


# =============================================================================
# BUILD KNOWLEDGE BASE
# =============================================================================

def main():

    print()
    print("=" * 100)
    print("BUILDING NEUROGUARD INITIAL MEDICAL KNOWLEDGE BASE")
    print("=" * 100)

    print()
    print(
        "Target directory:"
    )

    print(
        KNOWLEDGE_BASE_DIR
    )

    print()

    created = 0

    for document in DOCUMENTS:

        filename = document[
            "filename"
        ]

        path = (
            KNOWLEDGE_BASE_DIR
            /
            filename
        )

        output_document = {
            "title":
                document[
                    "title"
                ],

            "authors":
                document[
                    "authors"
                ],

            "year":
                document[
                    "year"
                ],

            "journal":
                document[
                    "journal"
                ],

            "doi":
                document[
                    "doi"
                ],

            "url":
                document[
                    "url"
                ],

            "source_type":
                document[
                    "source_type"
                ],

            "topics":
                document[
                    "topics"
                ],

            "text":
                document[
                    "text"
                ],

            "knowledge_base_note":
                (
                    "Curated research summary for NeuroGuard RAG. "
                    "Consult the original publication for full "
                    "clinical and methodological interpretation."
                ),
        }

        path.write_text(
            json.dumps(
                output_document,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        created += 1

        print(
            f"CREATED: {filename}"
        )

    print()
    print("=" * 100)
    print("KNOWLEDGE BASE BUILD COMPLETE")
    print("=" * 100)

    print(
        "Documents created:",
        created
    )

    print()

    print(
        "Knowledge base:"
    )

    print(
        KNOWLEDGE_BASE_DIR
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        (
            "These files contain curated summaries of real medical "
            "sources. They are retrieval aids, not replacements for "
            "the original publications."
        )
    )


if __name__ == "__main__":
    main()