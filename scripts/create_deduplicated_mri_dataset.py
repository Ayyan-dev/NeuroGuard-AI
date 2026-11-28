import os
import pandas as pd


# =========================================================
# PATHS
# =========================================================

INPUT_CSV = os.path.join(
    "data",
    "processed",
    "mri_metadata_dataset.csv"
)

OUTPUT_CSV = os.path.join(
    "data",
    "processed",
    "mri_metadata_deduplicated.csv"
)


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_CSV)


print("\nMRI DATASET DEDUPLICATION")
print("=" * 60)

print(
    "Original MRI records:",
    len(df)
)

print(
    "Original patients:",
    df["PTID"].nunique()
)


# =========================================================
# IDENTIFY TRAILING-A DUPLICATES
# =========================================================

def is_a_variant(filename):

    name = str(filename).lower()

    # Remove extension
    if name.endswith(".nii.gz"):
        name = name[:-7]

    elif name.endswith(".nii"):
        name = name[:-4]

    # Files such as:
    # _2a
    # _3a
    # _4a
    return name.endswith("a")


df["IS_A_VARIANT"] = (
    df["MRI_FILE"]
    .apply(is_a_variant)
)


print(
    "\nTrailing-a duplicate records:",
    df["IS_A_VARIANT"].sum()
)


# =========================================================
# KEEP NON-A VERSION
# =========================================================

clean_df = df[
    ~df["IS_A_VARIANT"]
].copy()


clean_df.drop(
    columns=["IS_A_VARIANT"],
    inplace=True
)


# =========================================================
# CHECK RESULTS
# =========================================================

print("\nDEDUPLICATED DATASET")
print("=" * 60)

print(
    "Unique MRI records:",
    len(clean_df)
)

print(
    "Unique patients:",
    clean_df["PTID"].nunique()
)


print("\nClass distribution:")

print(
    clean_df[
        "DIAGNOSIS"
    ].value_counts()
)


# =========================================================
# PATIENT CHECK
# =========================================================

patient_diagnoses = (
    clean_df
    .groupby("PTID")["DIAGNOSIS"]
    .nunique()
)


multi_label = (
    patient_diagnoses[
        patient_diagnoses > 1
    ]
)


print(
    "\nPatients with multiple diagnoses:",
    len(multi_label)
)


# =========================================================
# SCANS PER PATIENT
# =========================================================

scan_counts = (
    clean_df
    .groupby("PTID")
    .size()
)


print(
    "Minimum scans/patient:",
    scan_counts.min()
)

print(
    "Maximum scans/patient:",
    scan_counts.max()
)

print(
    "Mean scans/patient:",
    round(
        scan_counts.mean(),
        2
    )
)


print(
    "\nScan-count distribution:"
)

print(
    scan_counts
    .value_counts()
    .sort_index()
)


# =========================================================
# SAVE
# =========================================================

clean_df.to_csv(
    OUTPUT_CSV,
    index=False
)


print(
    "\nSaved deduplicated metadata:"
)

print(
    OUTPUT_CSV
)


print(
    "\nNo original MRI files were deleted."
)

print(
    "\nMRI deduplication complete!"
)