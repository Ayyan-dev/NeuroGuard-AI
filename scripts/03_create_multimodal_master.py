import pandas as pd
from pathlib import Path

BASE = Path(r"D:\python\fyp\final year project")
PROCESSED = BASE / "data" / "processed"

clinical_path = PROCESSED / "clinical_master_dataset.csv"
mri_path = PROCESSED / "mri_metadata_dataset.csv"

clinical = pd.read_csv(clinical_path, low_memory=False)
mri = pd.read_csv(mri_path)

# For first version, use baseline clinical visit only
clinical_bl = clinical[clinical["VISCODE"].astype(str).str.lower().isin(["bl", "sc"])].copy()

# Merge MRI with clinical data using subject ID
multi = mri.merge(
    clinical_bl,
    on="PTID",
    how="left"
)

# Remove rows without core clinical data
multi = multi.dropna(subset=["MMSCORE", "CDRSB"])

# Save final multimodal dataset
output_path = PROCESSED / "multimodal_master_dataset.csv"
multi.to_csv(output_path, index=False)

print("Multimodal master dataset created!")
print("Saved at:", output_path)
print("Shape:", multi.shape)

print("\nDiagnosis counts:")
print(multi["DIAGNOSIS"].value_counts())

print("\nMissing values:")
print(multi.isnull().sum())

print("\nPreview:")
print(multi.head())