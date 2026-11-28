
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]

MANIFEST = (
    ROOT / "data/processed/mri_vit"
    / "patient_mri_manifest.csv"
)

CACHE = (
    ROOT / "data/processed/mri_vit_pretrained_v2"
    / "slice_cache"
)

OUTPUT = (
    ROOT / "data/processed/mri_vit_pretrained_v2"
    / "mri_slice_quality_audit.png"
)

df = pd.read_csv(MANIFEST, dtype=str)

df = df[
    df["SPLIT"].str.upper() == "VALIDATION"
]

canvas = Image.new(
    "RGB",
    (672, 780),
    "white"
)

draw = ImageDraw.Draw(canvas)

labels = ["CN", "MCI", "AD"]

for i, label in enumerate(labels):

    subset = df[
        df["DIAGNOSIS"].str.upper() == label
    ]

    row = subset.iloc[0]

    ptid = row["PTID"]

    path = Path(row["MRI_PATH"])

    image = nib.load(str(path))

    print(
        f"{label} | {ptid} | "
        f"Shape: {image.shape} | "
        f"Orientation: {nib.aff2axcodes(image.affine)}"
    )

    print("MRI path:", path)

    cached = np.load(
        CACHE / f"{ptid}.npy",
        allow_pickle=False,
    )

    if cached.shape != (3, 224, 224):
        raise ValueError(
            f"Unexpected cached image shape: {cached.shape}"
        )

    draw.text(
        (10, i * 260 + 7),
        f"{label} - {ptid}",
        fill="black",
    )

    for j in range(3):

        slice_img = Image.fromarray(
            cached[j].astype(np.uint8)
        ).convert("RGB")

        canvas.paste(
            slice_img,
            (j * 224, i * 260 + 28),
        )

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

canvas.save(OUTPUT)

print("\nAUDIT IMAGE SAVED:")
print(OUTPUT)
