import os
import pandas as pd
from pathlib import Path

BASE = Path(r"D:\python\fyp\final year project")

MRI_FOLDER = BASE / "data" / "mri"
OUT = BASE / "data" / "processed"

OUT.mkdir(parents=True, exist_ok=True)

records = []

for label in ["CN", "MCI", "AD"]:
    class_folder = MRI_FOLDER / label

    for file in os.listdir(class_folder):
        if file.endswith(".nii") or file.endswith(".nii.gz"):
            subject_id = "_".join(file.split("_")[:3])

            records.append({
                "PTID": subject_id,
                "DIAGNOSIS": label,
                "MRI_FILE": file,
                "MRI_PATH": str(class_folder / file)
            })

df = pd.DataFrame(records)

output_path = OUT / "mri_metadata_dataset.csv"
df.to_csv(output_path, index=False)

print("MRI metadata dataset created successfully!")
print("Saved at:", output_path)
print("Shape:", df.shape)
print(df.head())
print("\nClass counts:")
print(df["DIAGNOSIS"].value_counts())