"""
Prepare MRI-aligned clinical dataset for NeuroGuard AI.

Strategy
--------
1. Load the finalized 384-patient MRI cohort.
2. Match the exact processed MRI filename against multimodal_master_dataset.csv.
3. Recover the corresponding VISCODE.
4. Select the same PTID + VISCODE from clinical_master_dataset.csv.
5. For patients without an exact MRI filename match:
      - prefer VISCODE == "sc"
      - otherwise use a deterministic earliest-visit rule.
6. Preserve the frozen MRI TRAIN / VALIDATION / TEST split.

No model is trained here.
"""

from pathlib import Path
import ntpath
import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLINICAL_FILE = (
    PROJECT_ROOT / "data" / "processed" / "clinical_master_dataset.csv"
)

MULTIMODAL_FILE = (
    PROJECT_ROOT / "data" / "processed" / "multimodal_master_dataset.csv"
)

MRI_RESULTS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline"
    / "full_adni_hippocampus_results.csv"
)

MRI_FEATURES_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)

SPLIT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mri_classifier"
    / "mri_classifier_split.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "clinical_model"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "clinical_aligned_384.csv"
SUMMARY_FILE = OUTPUT_DIR / "clinical_alignment_summary.txt"
FALLBACK_FILE = OUTPUT_DIR / "clinical_fallback_patients.csv"


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):
    print()
    print("=" * 100)
    print(text)
    print("=" * 100)


def normalize_mri_name(value):
    """
    Convert:
        C:\\...\\scan.nii
        scan.nii.gz

    into:
        scan
    """

    name = ntpath.basename(str(value)).strip()

    lower = name.lower()

    if lower.endswith(".nii.gz"):
        name = name[:-7]

    elif lower.endswith(".nii"):
        name = name[:-4]

    return name


def normalize_viscode(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    if value in {"", "nan", "none"}:
        return np.nan

    return value


def visit_sort_key(viscode):
    """
    Deterministic fallback visit ordering.

    Screening / initial visits come first, followed by
    month/year/follow-up visits.
    """

    if pd.isna(viscode):
        return (999, 999)

    code = str(viscode).strip().lower()

    priority = {
        "sc": (0, 0),
        "init": (1, 0),
        "4_init": (1, 1),
    }

    if code in priority:
        return priority[code]

    if code.startswith("m") and code[1:].isdigit():
        return (2, int(code[1:]))

    if code.startswith("4_m") and code[3:].isdigit():
        return (3, int(code[3:]))

    if code.startswith("y") and code[1:].isdigit():
        return (4, int(code[1:]))

    if code.startswith("v") and code[1:].isdigit():
        return (5, int(code[1:]))

    if code == "f":
        return (6, 0)

    return (100, 0)


# =============================================================================
# LOAD
# =============================================================================

heading("LOADING DATA")

clinical = pd.read_csv(CLINICAL_FILE)
multimodal = pd.read_csv(MULTIMODAL_FILE)
mri_results = pd.read_csv(MRI_RESULTS_FILE)
mri_features = pd.read_csv(MRI_FEATURES_FILE)
split_df = pd.read_csv(SPLIT_FILE)

print("Clinical rows:", len(clinical))
print("Clinical unique PTIDs:", clinical["PTID"].nunique())

print()
print("Multimodal rows:", len(multimodal))
print("Multimodal unique PTIDs:", multimodal["PTID"].nunique())

print()
print("MRI result rows:", len(mri_results))
print("MRI result unique PTIDs:", mri_results["PTID"].nunique())

print()
print("MRI feature rows:", len(mri_features))
print("MRI feature unique PTIDs:", mri_features["PTID"].nunique())

print()
print("Frozen split rows:", len(split_df))


# =============================================================================
# VERIFY FINAL MRI COHORT
# =============================================================================

heading("VERIFYING FINAL MRI COHORT")

mri_patients = (
    mri_features[
        [
            "PTID",
            "DIAGNOSIS",
            "SUBJECT_QC",
        ]
    ]
    .drop_duplicates("PTID")
    .copy()
)

if len(mri_patients) != 384:
    raise RuntimeError(
        f"Expected 384 finalized MRI patients, found {len(mri_patients)}."
    )

if mri_patients["PTID"].nunique() != 384:
    raise RuntimeError("MRI feature dataset does not contain 384 unique PTIDs.")

if split_df["PTID"].nunique() != 384:
    raise RuntimeError("Frozen MRI split does not contain 384 unique PTIDs.")

print("Final MRI cohort verified: 384 patients")


# =============================================================================
# NORMALIZE VISCODE
# =============================================================================

clinical["VISCODE"] = clinical["VISCODE"].map(normalize_viscode)
multimodal["VISCODE"] = multimodal["VISCODE"].map(normalize_viscode)


# =============================================================================
# BUILD EXACT MRI -> VISCODE MAP
# =============================================================================

heading("MATCHING EXACT PROCESSED MRI SCANS TO VISITS")

mri_results = mri_results.copy()
multimodal = multimodal.copy()

mri_results["MRI_KEY"] = mri_results["MRI_PATH"].map(normalize_mri_name)

multimodal["MRI_KEY_FILE"] = multimodal["MRI_FILE"].map(normalize_mri_name)
multimodal["MRI_KEY_PATH"] = multimodal["MRI_PATH"].map(normalize_mri_name)


candidate_matches = mri_results[
    [
        "PTID",
        "MRI_KEY",
    ]
].merge(
    multimodal[
        [
            "PTID",
            "VISCODE",
            "MRI_KEY_FILE",
            "MRI_KEY_PATH",
        ]
    ],
    on="PTID",
    how="left",
)


candidate_matches["EXACT_MATCH"] = (
    (candidate_matches["MRI_KEY"] == candidate_matches["MRI_KEY_FILE"])
    |
    (candidate_matches["MRI_KEY"] == candidate_matches["MRI_KEY_PATH"])
)


exact_matches = (
    candidate_matches[
        candidate_matches["EXACT_MATCH"]
    ]
    .copy()
)


# Check whether an exact MRI maps to conflicting VISCODE values.
conflicts = (
    exact_matches
    .groupby("PTID")["VISCODE"]
    .nunique(dropna=True)
)

conflicts = conflicts[conflicts > 1]

if len(conflicts) > 0:
    print()
    print("WARNING: PTIDs with conflicting exact VISCODE mappings:")
    print(conflicts.to_string())

    raise RuntimeError(
        "Conflicting exact MRI-to-VISCODE mappings detected."
    )


exact_visit_map = (
    exact_matches[
        [
            "PTID",
            "VISCODE",
        ]
    ]
    .drop_duplicates("PTID")
    .copy()
)


print(
    "Processed MRI patients:",
    mri_results["PTID"].nunique()
)

print(
    "Exact MRI-to-VISCODE matches:",
    exact_visit_map["PTID"].nunique()
)

print(
    "Patients requiring fallback:",
    384 - exact_visit_map["PTID"].nunique()
)

print()

print("Exact matched VISCODE counts:")

print(
    exact_visit_map["VISCODE"]
    .value_counts(dropna=False)
    .to_string()
)


# =============================================================================
# SELECT CLINICAL ROW
# =============================================================================

heading("SELECTING MRI-ALIGNED CLINICAL VISITS")

clinical_cohort = clinical[
    clinical["PTID"].isin(mri_patients["PTID"])
].copy()

exact_visit_dictionary = dict(
    zip(
        exact_visit_map["PTID"],
        exact_visit_map["VISCODE"],
    )
)

selected_rows = []
fallback_records = []

selection_counts = {
    "EXACT_MRI_VISIT": 0,
    "FALLBACK_SC": 0,
    "FALLBACK_OTHER": 0,
}


for ptid in mri_patients["PTID"]:

    patient_rows = clinical_cohort[
        clinical_cohort["PTID"] == ptid
    ].copy()

    if patient_rows.empty:
        raise RuntimeError(
            f"No clinical records found for MRI patient {ptid}."
        )

    # -------------------------------------------------------------------------
    # Exact MRI-linked visit
    # -------------------------------------------------------------------------

    if ptid in exact_visit_dictionary:

        target_viscode = exact_visit_dictionary[ptid]

        matched_rows = patient_rows[
            patient_rows["VISCODE"] == target_viscode
        ]

        if len(matched_rows) == 0:
            raise RuntimeError(
                f"Exact MRI VISCODE {target_viscode!r} for {ptid} "
                f"was not found in clinical_master_dataset.csv."
            )

        selected = matched_rows.iloc[0].copy()

        selected["VISIT_SELECTION"] = "EXACT_MRI_VISIT"
        selected["MRI_MATCHED_VISCODE"] = target_viscode

        selection_counts["EXACT_MRI_VISIT"] += 1

    # -------------------------------------------------------------------------
    # Fallback
    # -------------------------------------------------------------------------

    else:

        screening_rows = patient_rows[
            patient_rows["VISCODE"] == "sc"
        ]

        if len(screening_rows) > 0:

            selected = screening_rows.iloc[0].copy()

            selected["VISIT_SELECTION"] = "FALLBACK_SC"
            selected["MRI_MATCHED_VISCODE"] = np.nan

            selection_counts["FALLBACK_SC"] += 1

        else:

            patient_rows["_VISIT_SORT"] = patient_rows[
                "VISCODE"
            ].map(visit_sort_key)

            patient_rows = patient_rows.sort_values(
                "_VISIT_SORT"
            )

            selected = patient_rows.iloc[0].copy()

            selected["VISIT_SELECTION"] = "FALLBACK_OTHER"
            selected["MRI_MATCHED_VISCODE"] = np.nan

            selection_counts["FALLBACK_OTHER"] += 1

        fallback_records.append(
            {
                "PTID": ptid,
                "SELECTED_VISCODE": selected["VISCODE"],
                "SELECTION": selected["VISIT_SELECTION"],
                "AVAILABLE_VISCODES": ";".join(
                    sorted(
                        {
                            str(v)
                            for v in patient_rows["VISCODE"].dropna()
                        }
                    )
                ),
            }
        )

    selected_rows.append(selected)


selected_df = pd.DataFrame(selected_rows)


print("Selected rows:", len(selected_df))
print("Unique PTIDs:", selected_df["PTID"].nunique())

print()

for key, value in selection_counts.items():
    print(f"{key}: {value}")


# =============================================================================
# MERGE DIAGNOSIS / QC / SPLIT
# =============================================================================

heading("ADDING DIAGNOSIS, MRI QC AND FROZEN SPLIT")

# Remove any conflicting columns before merge.
for column in ["DIAGNOSIS", "SUBJECT_QC", "SPLIT"]:
    if column in selected_df.columns:
        selected_df = selected_df.drop(columns=[column])


aligned = selected_df.merge(
    mri_patients,
    on="PTID",
    how="inner",
    validate="one_to_one",
)


aligned = aligned.merge(
    split_df[
        [
            "PTID",
            "SPLIT",
        ]
    ],
    on="PTID",
    how="inner",
    validate="one_to_one",
)


if len(aligned) != 384:
    raise RuntimeError(
        f"Expected 384 aligned patients, found {len(aligned)}."
    )


# =============================================================================
# FINAL COLUMNS
# =============================================================================

columns = [
    "PTID",
    "DIAGNOSIS",
    "SPLIT",
    "SUBJECT_QC",

    "VISCODE",
    "MRI_MATCHED_VISCODE",
    "VISIT_SELECTION",

    "MMSCORE",
    "CDGLOBAL",
    "CDRSB",
    "FAQTOTAL",
    "ADAS_TOTSCORE",
    "ADAS13",

    "GENOTYPE",

    "PTGENDER",
    "PTEDUCAT",
    "PTRACCAT",
    "PTETHCAT",
    "PTMARRY",

    "FHQMOMAD",
    "FHQDADAD",
    "FHQSIB",

    "MH4CARD",
    "MH9ENDO",
    "MH2NEURL",
    "MH3HEAD",
    "MHPSYCH",
]


aligned = aligned[columns]


# =============================================================================
# VALIDATION
# =============================================================================

heading("FINAL CLINICAL ALIGNMENT VALIDATION")

print("Rows:", len(aligned))
print("Unique PTIDs:", aligned["PTID"].nunique())

print()
print("Diagnosis counts:")
print(aligned["DIAGNOSIS"].value_counts().to_string())

print()
print("Split counts:")
print(aligned["SPLIT"].value_counts().to_string())

print()
print("Visit selection:")
print(aligned["VISIT_SELECTION"].value_counts().to_string())

print()
print("Selected VISCODE:")
print(aligned["VISCODE"].value_counts(dropna=False).to_string())


# =============================================================================
# CHECK EXACT MATCH CONSISTENCY
# =============================================================================

exact_rows = aligned[
    aligned["VISIT_SELECTION"] == "EXACT_MRI_VISIT"
]

exact_consistency = (
    exact_rows["VISCODE"]
    ==
    exact_rows["MRI_MATCHED_VISCODE"]
).all()

print()
print(
    "All exact MRI-linked visits consistent:",
    exact_consistency,
)

if not exact_consistency:
    raise RuntimeError(
        "MRI-linked VISCODE consistency check failed."
    )


# =============================================================================
# MISSING VALUES
# =============================================================================

heading("MISSING VALUES")

missing = (
    aligned
    .isna()
    .sum()
    .sort_values(ascending=False)
)

print(missing.to_string())


# =============================================================================
# FALLBACK PATIENTS
# =============================================================================

heading("FALLBACK PATIENTS")

fallback_df = pd.DataFrame(fallback_records)

if len(fallback_df) == 0:

    print("No fallback patients.")

else:

    print(
        fallback_df.to_string(index=False)
    )


# =============================================================================
# SAVE
# =============================================================================

aligned.to_csv(
    OUTPUT_FILE,
    index=False,
)

fallback_df.to_csv(
    FALLBACK_FILE,
    index=False,
)


summary_lines = []

summary_lines.append(
    "NEUROGUARD AI - CLINICAL ALIGNMENT SUMMARY"
)

summary_lines.append(
    "=" * 80
)

summary_lines.append("")

summary_lines.append(
    f"Final patients: {len(aligned)}"
)

summary_lines.append(
    f"Unique PTIDs: {aligned['PTID'].nunique()}"
)

summary_lines.append("")

summary_lines.append(
    f"Exact MRI-linked visits: "
    f"{selection_counts['EXACT_MRI_VISIT']}"
)

summary_lines.append(
    f"Fallback screening visits: "
    f"{selection_counts['FALLBACK_SC']}"
)

summary_lines.append(
    f"Fallback other visits: "
    f"{selection_counts['FALLBACK_OTHER']}"
)

summary_lines.append("")

summary_lines.append(
    "Diagnosis:"
)

summary_lines.append(
    aligned["DIAGNOSIS"]
    .value_counts()
    .to_string()
)

summary_lines.append("")

summary_lines.append(
    "Split:"
)

summary_lines.append(
    aligned["SPLIT"]
    .value_counts()
    .to_string()
)

summary_lines.append("")

summary_lines.append(
    "Visit selection:"
)

summary_lines.append(
    aligned["VISIT_SELECTION"]
    .value_counts()
    .to_string()
)

summary_lines.append("")

summary_lines.append(
    "Missing values:"
)

summary_lines.append(
    missing.to_string()
)


SUMMARY_FILE.write_text(
    "\n".join(summary_lines),
    encoding="utf-8",
)


# =============================================================================
# COMPLETE
# =============================================================================

heading("CLINICAL ALIGNMENT COMPLETE")

print("Aligned clinical dataset:")
print(OUTPUT_FILE)

print()
print("Fallback patient report:")
print(FALLBACK_FILE)

print()
print("Summary:")
print(SUMMARY_FILE)

print()

print(
    "IMPORTANT: No missing-value imputation or model training "
    "has been performed yet."
)