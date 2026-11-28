import os
import pandas as pd
from sklearn.model_selection import train_test_split


CSV_PATH = os.path.join(
    "data",
    "processed",
    "mri_metadata_dataset.csv"
)

OUTPUT_DIR = os.path.join(
    "data",
    "processed"
)

df = pd.read_csv(CSV_PATH)


# -------------------------------------------------
# 1. Check whether a patient has multiple diagnoses
# -------------------------------------------------

patient_diagnosis_counts = (
    df.groupby("PTID")["DIAGNOSIS"]
    .nunique()
)

problem_patients = patient_diagnosis_counts[
    patient_diagnosis_counts > 1
]

print("\nPatients with multiple diagnosis labels:")
print(len(problem_patients))


# -------------------------------------------------
# 2. Create one row per patient
# -------------------------------------------------

patients = (
    df.groupby("PTID")
    .first()
    .reset_index()[["PTID", "DIAGNOSIS"]]
)

print("\nUnique patients:", len(patients))

print("\nPatient diagnosis counts:")
print(patients["DIAGNOSIS"].value_counts())


# -------------------------------------------------
# 3. Train / temp split
#    70% train
#    30% temp
# -------------------------------------------------

train_patients, temp_patients = train_test_split(
    patients,
    test_size=0.30,
    random_state=42,
    stratify=patients["DIAGNOSIS"]
)


# -------------------------------------------------
# 4. Validation / test split
#    15% validation
#    15% test
# -------------------------------------------------

val_patients, test_patients = train_test_split(
    temp_patients,
    test_size=0.50,
    random_state=42,
    stratify=temp_patients["DIAGNOSIS"]
)


# -------------------------------------------------
# 5. Assign scans based on PTID
# -------------------------------------------------

train_df = df[
    df["PTID"].isin(train_patients["PTID"])
].copy()

val_df = df[
    df["PTID"].isin(val_patients["PTID"])
].copy()

test_df = df[
    df["PTID"].isin(test_patients["PTID"])
].copy()


# -------------------------------------------------
# 6. Leakage check
# -------------------------------------------------

train_ids = set(train_df["PTID"])
val_ids = set(val_df["PTID"])
test_ids = set(test_df["PTID"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)


# -------------------------------------------------
# 7. Save CSV files
# -------------------------------------------------

train_path = os.path.join(
    OUTPUT_DIR,
    "mri_train_split.csv"
)

val_path = os.path.join(
    OUTPUT_DIR,
    "mri_val_split.csv"
)

test_path = os.path.join(
    OUTPUT_DIR,
    "mri_test_split.csv"
)

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)
test_df.to_csv(test_path, index=False)


# -------------------------------------------------
# 8. Print information
# -------------------------------------------------

def print_info(name, patient_df, scan_df):

    print(f"\n{name}")
    print("=" * 40)

    print("Patients:", len(patient_df))
    print("Scans:", len(scan_df))

    print("\nPatient classes:")
    print(patient_df["DIAGNOSIS"].value_counts())

    print("\nScan classes:")
    print(scan_df["DIAGNOSIS"].value_counts())


print_info(
    "TRAIN",
    train_patients,
    train_df
)

print_info(
    "VALIDATION",
    val_patients,
    val_df
)

print_info(
    "TEST",
    test_patients,
    test_df
)


print("\nTOTAL")
print("=" * 40)

print(
    "Patients:",
    len(train_patients)
    + len(val_patients)
    + len(test_patients)
)

print(
    "Scans:",
    len(train_df)
    + len(val_df)
    + len(test_df)
)

print("\nNo patient leakage detected.")

print("\nSaved:")
print(train_path)
print(val_path)
print(test_path)