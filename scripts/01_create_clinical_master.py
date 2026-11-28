import pandas as pd
from pathlib import Path

BASE = Path(r"D:\python\fyp\final year project")
CLINICAL = BASE / "data" / "clinical"
OUT = BASE / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

def read_csv(name):
    return pd.read_csv(CLINICAL / name, low_memory=False)

adas = read_csv("ADAS_29Jun2026.csv")
cdr = read_csv("CDR_29Jun2026.csv")
faq = read_csv("FAQ_29Jun2026.csv")
mmse = read_csv("MMSE_29Jun2026.csv")
apoe = read_csv("APOERES_29Jun2026.csv")
demog = read_csv("PTDEMOG_29Jun2026.csv")
fhq = read_csv("FHQ_29Jun2026.csv")
medhist = read_csv("MEDHIST_29Jun2026.csv")

# Keep useful columns only
adas = adas[["PTID", "VISCODE", "TOTSCORE", "TOTAL13"]].rename(
    columns={"TOTSCORE": "ADAS_TOTSCORE", "TOTAL13": "ADAS13"}
)

cdr = cdr[["PTID", "VISCODE", "CDGLOBAL", "CDRSB"]]

faq = faq[["PTID", "VISCODE", "FAQTOTAL"]]

mmse = mmse[["PTID", "VISCODE", "MMSCORE"]]

apoe = apoe[["PTID", "GENOTYPE"]].drop_duplicates("PTID")

demog = demog[["PTID", "PTGENDER", "PTEDUCAT", "PTRACCAT", "PTETHCAT", "PTMARRY"]].drop_duplicates("PTID")

fhq = fhq[["PTID", "FHQMOMAD", "FHQDADAD", "FHQSIB"]].drop_duplicates("PTID")

medhist_cols = ["PTID", "MH4CARD", "MH9ENDO", "MH2NEURL", "MH3HEAD", "MHPSYCH"]
medhist = medhist[medhist_cols].drop_duplicates("PTID")

# Start from MMSE because it has many cognitive visits
master = mmse.copy()

# Merge visit-level tables
for df in [cdr, faq, adas]:
    master = master.merge(df, on=["PTID", "VISCODE"], how="left")

# Merge subject-level tables
for df in [apoe, demog, fhq, medhist]:
    master = master.merge(df, on="PTID", how="left")

# Clean duplicate rows
master = master.drop_duplicates()

# Save
output_path = OUT / "clinical_master_dataset.csv"
master.to_csv(output_path, index=False)

print("Clinical master dataset created successfully!")
print("Saved at:", output_path)
print("Shape:", master.shape)
print("\nColumns:")
print(master.columns.tolist())

print("\nMissing values:")
print(master.isnull().sum())