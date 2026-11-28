"""
run_full_432_adni_hippocampus_pipeline.py

FULL ADNI HIPPOCAMPUS PIPELINE
==============================

Frozen validated pipeline:

1. Deduplicated ADNI MRI metadata
2. Deterministic full-sampling ADNI -> MNI registration
3. Harvard-Oxford LEFT / RIGHT hippocampus localization
4. Fixed 35 x 51 x 35 ROI
5. MSD-compatible MONAI preprocessing to 64 x 64 x 64
6. LEFT  = original
7. RIGHT = X-mirrored before U-Net
8. 3D hippocampus U-Net
9. RIGHT prediction flipped back
10. Atlas-aware CLASS-WISE connected-component selection
11. Spatial engineering QC
12. Feature extraction
13. PASS / REVIEW / ERROR logging

IMPORTANT
---------
- Atlas overlap is NOT true segmentation Dice.
- PASS/REVIEW are engineering QC labels.
- The script is resumable.
"""

from pathlib import Path
import json
import time
import traceback

import numpy as np
import pandas as pd
import torch
import nibabel as nib
import SimpleITK as sitk

from scipy import ndimage

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ScaleIntensityRangePercentilesd,
    ResizeWithPadOrCropd,
    EnsureTyped,
)

from hippocampus_unet3d import HippocampusUNet3D


# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mri_metadata_deduplicated.csv"
)

MRI_ROOT = (
    PROJECT_ROOT
    / "data"
    / "mri"
)

MNI_PATH = (
    PROJECT_ROOT
    / "data"
    / "templates"
    / "MNI152_T1_1mm.nii.gz"
)

ATLAS_PATH = (
    PROJECT_ROOT
    / "data"
    / "atlases"
    / "harvard_oxford_hippocampus_mask_mni152.nii.gz"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "best_hippocampus_unet3d.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline"
)

REGISTERED_DIR = OUTPUT_DIR / "registered"
ROI_DIR = OUTPUT_DIR / "rois"
RAW_PRED_DIR = OUTPUT_DIR / "raw_predictions"
FINAL_PRED_DIR = OUTPUT_DIR / "atlas_aware_predictions"
STATUS_DIR = OUTPUT_DIR / "status"

for folder in [
    OUTPUT_DIR,
    REGISTERED_DIR,
    ROI_DIR,
    RAW_PRED_DIR,
    FINAL_PRED_DIR,
    STATUS_DIR,
]:
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

RESULTS_CSV = (
    OUTPUT_DIR
    / "full_adni_hippocampus_results.csv"
)

FEATURES_CSV = (
    OUTPUT_DIR
    / "hippocampus_features.csv"
)

ERRORS_CSV = (
    OUTPUT_DIR
    / "errors.csv"
)

SUMMARY_TXT = (
    OUTPUT_DIR
    / "full_pipeline_summary.txt"
)


# =============================================================================
# FROZEN ROI / QC SETTINGS
# =============================================================================

TARGET_ROI_SHAPE = np.array(
    [35, 51, 35],
    dtype=int,
)

FINAL_SHAPE = (
    64,
    64,
    64,
)

DILATION_ITERATIONS = 5

MAX_CENTROID_DISTANCE = 12.0
MIN_INSIDE_DILATED_ATLAS = 0.40
MIN_LARGEST_COMPONENT_FRACTION = 0.70
MAX_COMPONENTS = 6
MIN_FOREGROUND_VOXELS = 150
MAX_FOREGROUND_VOXELS = 7000


# =============================================================================
# DETERMINISM
# =============================================================================

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(
    1
)


# =============================================================================
# DEVICE
# =============================================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print()
print("=" * 100)
print("FULL 432-SCAN ADNI HIPPOCAMPUS PIPELINE")
print("=" * 100)

print(
    "Device:",
    device,
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )

print(
    "SimpleITK threads:",
    sitk.ProcessObject.GetGlobalDefaultNumberOfThreads(),
)

print(
    "Registration metric sampling:",
    "NONE",
)

print(
    "LEFT:",
    "ORIGINAL",
)

print(
    "RIGHT:",
    "X-MIRRORED before U-Net",
)


# =============================================================================
# MODEL
# =============================================================================

model = HippocampusUNet3D(
    in_channels=1,
    out_channels=3,
).to(device)

state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True,
)

model.load_state_dict(
    state_dict
)

model.eval()

print(
    "U-Net parameters:",
    sum(
        p.numel()
        for p in model.parameters()
    ),
)


# =============================================================================
# MONAI PREPROCESSING
# =============================================================================

roi_transform = Compose(
    [
        LoadImaged(
            keys=["image"],
            image_only=False,
        ),

        EnsureChannelFirstd(
            keys=["image"],
        ),

        Orientationd(
            keys=["image"],
            axcodes="RAS",
        ),

        Spacingd(
            keys=["image"],
            pixdim=(1.0, 1.0, 1.0),
            mode="bilinear",
        ),

        ScaleIntensityRangePercentilesd(
            keys=["image"],
            lower=1,
            upper=99,
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),

        ResizeWithPadOrCropd(
            keys=["image"],
            spatial_size=FINAL_SHAPE,
            mode="constant",
        ),

        EnsureTyped(
            keys=["image"],
            dtype=torch.float32,
        ),
    ]
)


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 100)
    print(text)
    print("=" * 100)


def remove_nifti_extension(filename):

    filename = str(filename)

    if filename.lower().endswith(".nii.gz"):
        return filename[:-7]

    if filename.lower().endswith(".nii"):
        return filename[:-4]

    return filename


# =============================================================================
# MRI INDEX
# =============================================================================

def index_mri_files(root):

    heading(
        "INDEXING ADNI MRI FILES"
    )

    index = {}
    total = 0

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        if path.name.startswith("._"):
            continue

        lower = path.name.lower()

        if not (
            lower.endswith(".nii")
            or
            lower.endswith(".nii.gz")
        ):
            continue

        stem = remove_nifti_extension(
            path.name
        )

        resolved = path.resolve()

        if stem not in index:
            index[stem] = resolved

        else:

            old = index[stem]

            if (
                str(resolved).lower().endswith(".nii")
                and
                not str(old).lower().endswith(".nii")
            ):
                index[stem] = resolved

        total += 1

    print(
        "Medical MRI files indexed:",
        total,
    )

    print(
        "Unique MRI stems:",
        len(index),
    )

    return index


def resolve_mri_path(row, index):

    for field in [
        "MRI_FILE",
        "MRI_PATH",
    ]:

        if field in row.index:

            value = str(
                row[field]
            )

            stem = remove_nifti_extension(
                Path(value).name
            )

            if stem in index:
                return index[stem]

    ptid = str(
        row["PTID"]
    )

    matches = [
        path
        for stem, path
        in index.items()
        if stem.startswith(ptid)
    ]

    if not matches:
        raise FileNotFoundError(
            f"No MRI found for {ptid}"
        )

    return sorted(
        matches
    )[0]


# =============================================================================
# NORMALIZED REGISTRATION QC
# =============================================================================

def normalize_array(array):

    array = np.asarray(
        array,
        dtype=np.float32,
    )

    finite = np.isfinite(array)

    if not finite.any():
        return np.zeros_like(array)

    values = array[finite]

    low = np.percentile(
        values,
        1,
    )

    high = np.percentile(
        values,
        99,
    )

    if high <= low:
        return np.zeros_like(array)

    array = np.clip(
        array,
        low,
        high,
    )

    array = (
        array - low
    ) / (
        high - low + 1e-8
    )

    return array


def image_correlation(a, b):

    a = normalize_array(
        a
    ).reshape(-1)

    b = normalize_array(
        b
    ).reshape(-1)

    if (
        a.std() == 0
        or
        b.std() == 0
    ):
        return 0.0

    return float(
        np.corrcoef(
            a,
            b,
        )[0, 1]
    )


def normalized_mad(a, b):

    a = normalize_array(a)
    b = normalize_array(b)

    return float(
        np.mean(
            np.abs(
                a - b
            )
        )
    )


# =============================================================================
# REGISTRATION
# =============================================================================

def register_to_mni(moving_path):

    fixed = sitk.ReadImage(
        str(MNI_PATH),
        sitk.sitkFloat32,
    )

    moving = sitk.ReadImage(
        str(moving_path),
        sitk.sitkFloat32,
    )


    # -------------------------------------------------------------------------
    # RIGID
    # -------------------------------------------------------------------------

    initial_rigid = (
        sitk.CenteredTransformInitializer(
            fixed,
            moving,
            sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )
    )

    rigid = sitk.ImageRegistrationMethod()

    rigid.SetMetricAsMattesMutualInformation(
        numberOfHistogramBins=50
    )

    rigid.SetMetricSamplingStrategy(
        rigid.NONE
    )

    rigid.SetInterpolator(
        sitk.sitkLinear
    )

    rigid.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=150,
        convergenceMinimumValue=1e-7,
        convergenceWindowSize=15,
    )

    rigid.SetOptimizerScalesFromPhysicalShift()

    rigid.SetShrinkFactorsPerLevel(
        [4, 2, 1]
    )

    rigid.SetSmoothingSigmasPerLevel(
        [2, 1, 0]
    )

    rigid.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    rigid.SetInitialTransform(
        initial_rigid,
        inPlace=False,
    )

    rigid_transform = rigid.Execute(
        fixed,
        moving,
    )

    rigid_metric = float(
        rigid.GetMetricValue()
    )


    # -------------------------------------------------------------------------
    # AFFINE
    # -------------------------------------------------------------------------

    fixed_center_index = [
        value / 2.0
        for value
        in fixed.GetSize()
    ]

    fixed_center = (
        fixed.TransformContinuousIndexToPhysicalPoint(
            fixed_center_index
        )
    )

    affine_initial = sitk.AffineTransform(
        3
    )

    affine_initial.SetCenter(
        fixed_center
    )

    affine = sitk.ImageRegistrationMethod()

    affine.SetMetricAsMattesMutualInformation(
        numberOfHistogramBins=50
    )

    affine.SetMetricSamplingStrategy(
        affine.NONE
    )

    affine.SetInterpolator(
        sitk.sitkLinear
    )

    affine.SetOptimizerAsGradientDescent(
        learningRate=0.25,
        numberOfIterations=250,
        convergenceMinimumValue=1e-8,
        convergenceWindowSize=20,
    )

    affine.SetOptimizerScalesFromPhysicalShift()

    affine.SetShrinkFactorsPerLevel(
        [4, 2, 1]
    )

    affine.SetSmoothingSigmasPerLevel(
        [2, 1, 0]
    )

    affine.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    affine.SetMovingInitialTransform(
        rigid_transform
    )

    affine.SetInitialTransform(
        affine_initial,
        inPlace=False,
    )

    affine_transform = affine.Execute(
        fixed,
        moving,
    )

    affine_metric = float(
        affine.GetMetricValue()
    )


    # -------------------------------------------------------------------------
    # FINAL COMPOSITE
    # -------------------------------------------------------------------------

    final_transform = sitk.CompositeTransform(
        3
    )

    final_transform.AddTransform(
        rigid_transform
    )

    final_transform.AddTransform(
        affine_transform
    )

    final_transform.FlattenTransform()

    registered = sitk.Resample(
        moving,
        fixed,
        final_transform,
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32,
    )

    fixed_array = np.transpose(
        sitk.GetArrayFromImage(
            fixed
        ),
        (2, 1, 0),
    )

    registered_array = np.transpose(
        sitk.GetArrayFromImage(
            registered
        ),
        (2, 1, 0),
    )

    corr = image_correlation(
        fixed_array,
        registered_array,
    )

    mad = normalized_mad(
        fixed_array,
        registered_array,
    )

    return (
        registered,
        registered_array,
        rigid_metric,
        affine_metric,
        corr,
        mad,
    )


# =============================================================================
# ROI
# =============================================================================

def extract_fixed_roi(
    volume,
    center,
    target_size,
):

    center = np.round(
        center
    ).astype(int)

    target_size = np.array(
        target_size,
        dtype=int,
    )

    start = (
        center
        -
        target_size // 2
    )

    end = (
        start
        +
        target_size
    )

    source_start = np.maximum(
        start,
        0,
    )

    source_end = np.minimum(
        end,
        np.array(
            volume.shape
        ),
    )

    crop = volume[
        source_start[0]:source_end[0],
        source_start[1]:source_end[1],
        source_start[2]:source_end[2],
    ]

    pad_before = np.maximum(
        -start,
        0,
    )

    pad_after = np.maximum(
        end
        -
        np.array(
            volume.shape
        ),
        0,
    )

    if np.any(pad_before) or np.any(pad_after):

        crop = np.pad(
            crop,
            (
                (
                    int(pad_before[0]),
                    int(pad_after[0]),
                ),
                (
                    int(pad_before[1]),
                    int(pad_after[1]),
                ),
                (
                    int(pad_before[2]),
                    int(pad_after[2]),
                ),
            ),
            mode="constant",
            constant_values=0,
        )

    if tuple(
        crop.shape
    ) != tuple(
        target_size
    ):
        raise RuntimeError(
            f"Unexpected ROI shape: "
            f"{crop.shape}"
        )

    return (
        crop,
        start,
    )


mni_nib = nib.load(
    str(MNI_PATH)
)


def save_roi(
    roi,
    start,
    path,
):

    affine = mni_nib.affine.copy()

    world_origin = (
        nib.affines.apply_affine(
            mni_nib.affine,
            start,
        )
    )

    affine[:3, 3] = world_origin

    image = nib.Nifti1Image(
        roi.astype(
            np.float32
        ),
        affine,
    )

    nib.save(
        image,
        str(path),
    )


# =============================================================================
# CENTER PAD
# =============================================================================

def center_pad_to_64(volume):

    target = np.array(
        FINAL_SHAPE,
        dtype=int,
    )

    shape = np.array(
        volume.shape,
        dtype=int,
    )

    diff = (
        target - shape
    )

    before = diff // 2

    after = (
        diff - before
    )

    return np.pad(
        volume,
        (
            (
                int(before[0]),
                int(after[0]),
            ),
            (
                int(before[1]),
                int(after[1]),
            ),
            (
                int(before[2]),
                int(after[2]),
            ),
        ),
        mode="constant",
    )


# =============================================================================
# U-NET
# =============================================================================

def run_unet(tensor):

    tensor = torch.as_tensor(
        tensor,
        dtype=torch.float32,
    )

    model_input = tensor.unsqueeze(
        0
    ).to(device)

    with torch.no_grad():

        logits = model(
            model_input
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        prediction = torch.argmax(
            probabilities,
            dim=1,
        )

    return (
        prediction[
            0
        ]
        .detach()
        .cpu()
        .numpy()
        .astype(np.uint8),
        probabilities[
            0
        ]
        .detach()
        .cpu()
        .numpy(),
    )


# =============================================================================
# BASIC QC
# =============================================================================

def get_centroid(mask):

    coords = np.argwhere(
        mask > 0
    )

    if len(coords) == 0:

        return np.array(
            [
                np.nan,
                np.nan,
                np.nan,
            ]
        )

    return coords.mean(
        axis=0
    )


def centroid_distance(
    a,
    b,
):

    if (
        np.any(np.isnan(a))
        or
        np.any(np.isnan(b))
    ):
        return np.nan

    return float(
        np.linalg.norm(
            a - b
        )
    )


def binary_dice(
    a,
    b,
):

    a = a > 0
    b = b > 0

    denominator = (
        a.sum()
        +
        b.sum()
    )

    if denominator == 0:
        return 0.0

    return float(
        2
        *
        np.logical_and(
            a,
            b,
        ).sum()
        /
        denominator
    )


def component_metrics(mask):

    labels, number = ndimage.label(
        mask > 0
    )

    if number == 0:

        return (
            0,
            0.0,
        )

    sizes = ndimage.sum(
        mask > 0,
        labels,
        range(
            1,
            number + 1
        ),
    )

    sizes = np.asarray(
        sizes
    )

    largest_fraction = (
        float(
            sizes.max()
            /
            sizes.sum()
        )
    )

    return (
        int(number),
        largest_fraction,
    )


# =============================================================================
# ATLAS-AWARE COMPONENT SELECTION
# =============================================================================

def choose_component(
    class_mask,
    dilated_atlas,
    atlas_centroid,
):

    labels, number = ndimage.label(
        class_mask > 0
    )

    if number == 0:
        return np.zeros_like(
            class_mask,
            dtype=bool,
        )

    candidates = []

    for component_id in range(
        1,
        number + 1,
    ):

        component = (
            labels == component_id
        )

        size = int(
            component.sum()
        )

        inside = int(
            np.logical_and(
                component,
                dilated_atlas,
            ).sum()
        )

        fraction = (
            inside / size
            if size > 0
            else 0
        )

        center = get_centroid(
            component
        )

        distance = centroid_distance(
            center,
            atlas_centroid,
        )

        if np.isnan(distance):
            distance = float("inf")

        candidates.append(
            (
                inside,
                fraction,
                -distance,
                size,
                component_id,
            )
        )

    candidates.sort(
        reverse=True
    )

    best_id = candidates[
        0
    ][4]

    return (
        labels
        ==
        best_id
    )


def atlas_aware_prediction(
    prediction,
    dilated_atlas,
    atlas_centroid,
):

    cleaned = np.zeros_like(
        prediction
    )

    for class_id in [
        1,
        2,
    ]:

        selected = choose_component(
            prediction == class_id,
            dilated_atlas,
            atlas_centroid,
        )

        cleaned[
            selected
        ] = class_id

    return cleaned


# =============================================================================
# SPATIAL QC
# =============================================================================

def spatial_qc(
    prediction,
    atlas_mask,
    dilated_atlas,
    atlas_centroid,
):

    binary = prediction > 0

    foreground = int(
        binary.sum()
    )

    anterior = int(
        np.sum(
            prediction == 1
        )
    )

    posterior = int(
        np.sum(
            prediction == 2
        )
    )

    centroid = get_centroid(
        binary
    )

    centroid_dist = centroid_distance(
        centroid,
        atlas_centroid,
    )

    components, largest_fraction = (
        component_metrics(
            binary
        )
    )

    overlap = binary_dice(
        binary,
        atlas_mask,
    )

    if foreground > 0:

        inside = int(
            np.logical_and(
                binary,
                dilated_atlas,
            ).sum()
        )

        near_atlas = (
            inside / foreground
        )

    else:

        near_atlas = 0.0

    flags = []

    if foreground < MIN_FOREGROUND_VOXELS:
        flags.append(
            "TOO_SMALL"
        )

    if foreground > MAX_FOREGROUND_VOXELS:
        flags.append(
            "TOO_LARGE"
        )

    if (
        not np.isnan(
            centroid_dist
        )
        and
        centroid_dist
        >
        MAX_CENTROID_DISTANCE
    ):
        flags.append(
            "CENTROID_TOO_FAR"
        )

    if (
        near_atlas
        <
        MIN_INSIDE_DILATED_ATLAS
    ):
        flags.append(
            "LOW_ATLAS_NEIGHBORHOOD_COVERAGE"
        )

    if (
        largest_fraction
        <
        MIN_LARGEST_COMPONENT_FRACTION
    ):
        flags.append(
            "FRAGMENTED"
        )

    if components > MAX_COMPONENTS:
        flags.append(
            "TOO_MANY_COMPONENTS"
        )

    if (
        anterior == 0
        or
        posterior == 0
    ):
        flags.append(
            "MISSING_SUBREGION_CLASS"
        )

    qc = (
        "PASS"
        if not flags
        else "REVIEW"
    )

    return {
        "qc":
            qc,

        "flags":
            flags,

        "foreground":
            foreground,

        "anterior":
            anterior,

        "posterior":
            posterior,

        "centroid_distance":
            centroid_dist,

        "components":
            components,

        "largest_component_fraction":
            largest_fraction,

        "atlas_overlap":
            overlap,

        "near_atlas":
            near_atlas,
    }


# =============================================================================
# FEATURE EXTRACTION
# =============================================================================

def extract_features(
    left_prediction,
    right_prediction,
):

    left_anterior = int(
        np.sum(
            left_prediction == 1
        )
    )

    left_posterior = int(
        np.sum(
            left_prediction == 2
        )
    )

    right_anterior = int(
        np.sum(
            right_prediction == 1
        )
    )

    right_posterior = int(
        np.sum(
            right_prediction == 2
        )
    )

    left_total = (
        left_anterior
        +
        left_posterior
    )

    right_total = (
        right_anterior
        +
        right_posterior
    )

    bilateral_total = (
        left_total
        +
        right_total
    )

    asymmetry = (
        abs(
            left_total
            -
            right_total
        )
        /
        (
            left_total
            +
            right_total
            +
            1e-8
        )
    )

    return {
        "LEFT_ANTERIOR_VOLUME":
            left_anterior,

        "LEFT_POSTERIOR_VOLUME":
            left_posterior,

        "LEFT_TOTAL_VOLUME":
            left_total,

        "RIGHT_ANTERIOR_VOLUME":
            right_anterior,

        "RIGHT_POSTERIOR_VOLUME":
            right_posterior,

        "RIGHT_TOTAL_VOLUME":
            right_total,

        "BILATERAL_HIPPOCAMPUS_VOLUME":
            bilateral_total,

        "HIPPOCAMPUS_ASYMMETRY":
            asymmetry,
    }


# =============================================================================
# ATLAS PREPARATION
# =============================================================================

heading(
    "PREPARING HIPPOCAMPUS ATLAS"
)

atlas_img = nib.load(
    str(ATLAS_PATH)
)

atlas = atlas_img.get_fdata()

coords = np.argwhere(
    atlas > 0
)

world = nib.affines.apply_affine(
    atlas_img.affine,
    coords,
)

left_coords = coords[
    world[:, 0] < 0
]

right_coords = coords[
    world[:, 0] > 0
]

left_center = left_coords.mean(
    axis=0
)

right_center = right_coords.mean(
    axis=0
)

left_full = np.zeros_like(
    atlas,
    dtype=np.uint8,
)

right_full = np.zeros_like(
    atlas,
    dtype=np.uint8,
)

left_full[
    tuple(
        left_coords.T
    )
] = 1

right_full[
    tuple(
        right_coords.T
    )
] = 1

left_roi_mask, _ = extract_fixed_roi(
    left_full,
    left_center,
    TARGET_ROI_SHAPE,
)

right_roi_mask, _ = extract_fixed_roi(
    right_full,
    right_center,
    TARGET_ROI_SHAPE,
)

left_mask_64 = (
    center_pad_to_64(
        left_roi_mask
    )
    >
    0
)

right_mask_64 = (
    center_pad_to_64(
        right_roi_mask
    )
    >
    0
)

left_dilated = (
    ndimage.binary_dilation(
        left_mask_64,
        iterations=DILATION_ITERATIONS,
    )
)

right_dilated = (
    ndimage.binary_dilation(
        right_mask_64,
        iterations=DILATION_ITERATIONS,
    )
)

left_atlas_centroid = get_centroid(
    left_mask_64
)

right_atlas_centroid = get_centroid(
    right_mask_64
)


# =============================================================================
# METADATA
# =============================================================================

metadata = pd.read_csv(
    METADATA_PATH
)

print(
    "Metadata rows:",
    len(
        metadata
    ),
)

print(
    "Diagnosis counts:"
)

print(
    metadata[
        "DIAGNOSIS"
    ].value_counts()
)

mri_index = index_mri_files(
    MRI_ROOT
)


# =============================================================================
# RESULT STORAGE
# =============================================================================

results = []

features = []

errors = []


# =============================================================================
# MAIN LOOP
# =============================================================================

heading(
    "STARTING FULL PIPELINE"
)

total_subjects = len(
    metadata
)

start_all = time.time()


for index, row in metadata.iterrows():

    number = (
        index + 1
    )

    ptid = str(
        row[
            "PTID"
        ]
    )

    diagnosis = str(
        row[
            "DIAGNOSIS"
        ]
    )

    print()
    print(
        "-" * 100
    )

    print(
        f"[{number}/{total_subjects}] "
        f"{ptid} | {diagnosis}"
    )

    print(
        "-" * 100
    )

    subject_start = time.time()

    status_path = (
        STATUS_DIR
        /
        f"{ptid}.json"
    )

    try:

        # ---------------------------------------------------------------------
        # RESUME COMPLETED SUBJECT
        # ---------------------------------------------------------------------

        if status_path.exists():

            with open(
                status_path,
                "r",
                encoding="utf-8",
            ) as file:

                status = json.load(
                    file
                )

            if status.get(
                "completed",
                False,
            ):

                print(
                    "Already completed -> skipping."
                )

                continue


        # ---------------------------------------------------------------------
        # MRI
        # ---------------------------------------------------------------------

        mri_path = resolve_mri_path(
            row,
            mri_index,
        )

        print(
            "MRI:",
            mri_path,
        )


        # ---------------------------------------------------------------------
        # REGISTRATION CACHE
        # ---------------------------------------------------------------------

        registered_path = (
            REGISTERED_DIR
            /
            f"{ptid}_registered_to_mni.nii.gz"
        )

        if registered_path.exists():

            print(
                "Using cached registration."
            )

            registered_img = nib.load(
                str(
                    registered_path
                )
            )

            registered = (
                registered_img.get_fdata(
                    dtype=np.float32
                )
            )

            rigid_metric = np.nan
            affine_metric = np.nan
            mni_corr = np.nan
            mni_mad = np.nan

        else:

            print(
                "Running deterministic registration..."
            )

            (
                registered_sitk,
                registered,
                rigid_metric,
                affine_metric,
                mni_corr,
                mni_mad,
            ) = register_to_mni(
                mri_path
            )

            sitk.WriteImage(
                registered_sitk,
                str(
                    registered_path
                ),
            )

            print(
                "Registration saved."
            )


        # ---------------------------------------------------------------------
        # ROIs
        # ---------------------------------------------------------------------

        left_roi, left_start = extract_fixed_roi(
            registered,
            left_center,
            TARGET_ROI_SHAPE,
        )

        right_roi, right_start = extract_fixed_roi(
            registered,
            right_center,
            TARGET_ROI_SHAPE,
        )

        subject_roi_dir = (
            ROI_DIR
            /
            ptid
        )

        subject_roi_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        left_roi_path = (
            subject_roi_dir
            /
            f"{ptid}_left_roi.nii.gz"
        )

        right_roi_path = (
            subject_roi_dir
            /
            f"{ptid}_right_roi.nii.gz"
        )

        save_roi(
            left_roi,
            left_start,
            left_roi_path,
        )

        save_roi(
            right_roi,
            right_start,
            right_roi_path,
        )


        # ---------------------------------------------------------------------
        # MONAI PREPROCESSING
        # ---------------------------------------------------------------------

        left_tensor = roi_transform(
            {
                "image":
                    str(
                        left_roi_path
                    )
            }
        )[
            "image"
        ]

        right_tensor = roi_transform(
            {
                "image":
                    str(
                        right_roi_path
                    )
            }
        )[
            "image"
        ]

        left_tensor = torch.as_tensor(
            left_tensor,
            dtype=torch.float32,
        )

        right_tensor = torch.as_tensor(
            right_tensor,
            dtype=torch.float32,
        )


        # ---------------------------------------------------------------------
        # RIGHT MIRROR
        # ---------------------------------------------------------------------

        right_tensor_mirrored = torch.flip(
            right_tensor,
            dims=[
                1
            ],
        )


        # ---------------------------------------------------------------------
        # U-NET
        # ---------------------------------------------------------------------

        left_raw, _ = run_unet(
            left_tensor
        )

        right_mirrored_raw, _ = run_unet(
            right_tensor_mirrored
        )

        right_raw = np.flip(
            right_mirrored_raw,
            axis=0,
        ).copy()


        # ---------------------------------------------------------------------
        # SAVE RAW PREDICTIONS
        # ---------------------------------------------------------------------

        raw_subject_dir = (
            RAW_PRED_DIR
            /
            ptid
        )

        raw_subject_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(
            raw_subject_dir
            /
            f"{ptid}_left_raw.npy",
            left_raw,
        )

        np.save(
            raw_subject_dir
            /
            f"{ptid}_right_raw.npy",
            right_raw,
        )


        # ---------------------------------------------------------------------
        # ATLAS-AWARE CLEANING
        # ---------------------------------------------------------------------

        left_final = atlas_aware_prediction(
            left_raw,
            left_dilated,
            left_atlas_centroid,
        )

        right_final = atlas_aware_prediction(
            right_raw,
            right_dilated,
            right_atlas_centroid,
        )


        # ---------------------------------------------------------------------
        # SAVE FINAL PREDICTIONS
        # ---------------------------------------------------------------------

        final_subject_dir = (
            FINAL_PRED_DIR
            /
            ptid
        )

        final_subject_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(
            final_subject_dir
            /
            f"{ptid}_left_atlas_aware.npy",
            left_final,
        )

        np.save(
            final_subject_dir
            /
            f"{ptid}_right_atlas_aware.npy",
            right_final,
        )


        # ---------------------------------------------------------------------
        # QC
        # ---------------------------------------------------------------------

        left_qc = spatial_qc(
            left_final,
            left_mask_64,
            left_dilated,
            left_atlas_centroid,
        )

        right_qc = spatial_qc(
            right_final,
            right_mask_64,
            right_dilated,
            right_atlas_centroid,
        )

        subject_qc = (
            "PASS"
            if (
                left_qc[
                    "qc"
                ]
                ==
                "PASS"
                and
                right_qc[
                    "qc"
                ]
                ==
                "PASS"
            )
            else
            "REVIEW"
        )


        # ---------------------------------------------------------------------
        # FEATURES
        # ---------------------------------------------------------------------

        feature_row = extract_features(
            left_final,
            right_final,
        )

        feature_row.update(
            {
                "PTID":
                    ptid,

                "DIAGNOSIS":
                    diagnosis,

                "LEFT_QC":
                    left_qc[
                        "qc"
                    ],

                "RIGHT_QC":
                    right_qc[
                        "qc"
                    ],

                "SUBJECT_QC":
                    subject_qc,
            }
        )

        features.append(
            feature_row
        )


        # ---------------------------------------------------------------------
        # RESULT
        # ---------------------------------------------------------------------

        elapsed = (
            time.time()
            -
            subject_start
        )

        result = {

            "PTID":
                ptid,

            "DIAGNOSIS":
                diagnosis,

            "MRI_PATH":
                str(
                    mri_path
                ),

            "RIGID_METRIC":
                rigid_metric,

            "AFFINE_METRIC":
                affine_metric,

            "MNI_CORRELATION":
                mni_corr,

            "MNI_MAD":
                mni_mad,

            "LEFT_QC":
                left_qc[
                    "qc"
                ],

            "LEFT_FLAGS":
                ";".join(
                    left_qc[
                        "flags"
                    ]
                ),

            "LEFT_FOREGROUND":
                left_qc[
                    "foreground"
                ],

            "LEFT_ANTERIOR":
                left_qc[
                    "anterior"
                ],

            "LEFT_POSTERIOR":
                left_qc[
                    "posterior"
                ],

            "LEFT_ATLAS_OVERLAP":
                left_qc[
                    "atlas_overlap"
                ],

            "LEFT_NEAR_ATLAS":
                left_qc[
                    "near_atlas"
                ],

            "LEFT_CENTROID_DISTANCE":
                left_qc[
                    "centroid_distance"
                ],

            "RIGHT_QC":
                right_qc[
                    "qc"
                ],

            "RIGHT_FLAGS":
                ";".join(
                    right_qc[
                        "flags"
                    ]
                ),

            "RIGHT_FOREGROUND":
                right_qc[
                    "foreground"
                ],

            "RIGHT_ANTERIOR":
                right_qc[
                    "anterior"
                ],

            "RIGHT_POSTERIOR":
                right_qc[
                    "posterior"
                ],

            "RIGHT_ATLAS_OVERLAP":
                right_qc[
                    "atlas_overlap"
                ],

            "RIGHT_NEAR_ATLAS":
                right_qc[
                    "near_atlas"
                ],

            "RIGHT_CENTROID_DISTANCE":
                right_qc[
                    "centroid_distance"
                ],

            "SUBJECT_QC":
                subject_qc,

            "SECONDS":
                elapsed,
        }

        results.append(
            result
        )


        # ---------------------------------------------------------------------
        # SAVE PROGRESS AFTER EVERY SUBJECT
        # ---------------------------------------------------------------------

        pd.DataFrame(
            results
        ).to_csv(
            RESULTS_CSV,
            index=False,
        )

        pd.DataFrame(
            features
        ).to_csv(
            FEATURES_CSV,
            index=False,
        )

        with open(
            status_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                {
                    "PTID":
                        ptid,

                    "completed":
                        True,

                    "subject_qc":
                        subject_qc,

                    "seconds":
                        elapsed,
                },
                file,
                indent=2,
            )


        print(
            "LEFT QC:",
            left_qc[
                "qc"
            ],
        )

        print(
            "RIGHT QC:",
            right_qc[
                "qc"
            ],
        )

        print(
            "SUBJECT QC:",
            subject_qc,
        )

        print(
            "Time:",
            f"{elapsed:.1f} sec",
        )


    except Exception as error:

        print()
        print(
            "ERROR:"
        )

        print(
            error
        )

        traceback.print_exc()

        errors.append(
            {
                "PTID":
                    ptid,

                "DIAGNOSIS":
                    diagnosis,

                "ERROR":
                    str(
                        error
                    ),
            }
        )

        pd.DataFrame(
            errors
        ).to_csv(
            ERRORS_CSV,
            index=False,
        )

        with open(
            status_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                {
                    "PTID":
                        ptid,

                    "completed":
                        False,

                    "error":
                        str(
                            error
                        ),
                },
                file,
                indent=2,
            )


# =============================================================================
# FINAL SUMMARY
# =============================================================================

heading(
    "FULL PIPELINE SUMMARY"
)

# Reload from saved files so resumed runs can still summarize prior output.
if RESULTS_CSV.exists():

    result_df = pd.read_csv(
        RESULTS_CSV
    )

else:

    result_df = pd.DataFrame()


if FEATURES_CSV.exists():

    feature_df = pd.read_csv(
        FEATURES_CSV
    )

else:

    feature_df = pd.DataFrame()


print(
    "Metadata rows:",
    len(
        metadata
    ),
)

print(
    "Completed result rows:",
    len(
        result_df
    ),
)


if len(
    result_df
) > 0:

    print()
    print(
        "SUBJECT QC:"
    )

    print(
        result_df[
            "SUBJECT_QC"
        ].value_counts()
    )

    print()
    print(
        "LEFT QC:"
    )

    print(
        result_df[
            "LEFT_QC"
        ].value_counts()
    )

    print()
    print(
        "RIGHT QC:"
    )

    print(
        result_df[
            "RIGHT_QC"
        ].value_counts()
    )

    print()
    print(
        "QC BY DIAGNOSIS:"
    )

    print(
        pd.crosstab(
            result_df[
                "DIAGNOSIS"
            ],
            result_df[
                "SUBJECT_QC"
            ],
        )
    )


total_time = (
    time.time()
    -
    start_all
)


print()
print(
    "Total runtime:",
    f"{total_time / 3600:.2f} hours",
)


with open(
    SUMMARY_TXT,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "FULL ADNI HIPPOCAMPUS PIPELINE SUMMARY\n"
    )

    file.write(
        "=" * 80
        +
        "\n\n"
    )

    file.write(
        f"Metadata scans: "
        f"{len(metadata)}\n"
    )

    file.write(
        f"Completed rows: "
        f"{len(result_df)}\n"
    )

    file.write(
        f"Feature rows: "
        f"{len(feature_df)}\n"
    )

    file.write(
        f"Runtime hours: "
        f"{total_time / 3600:.2f}\n\n"
    )

    if len(
        result_df
    ) > 0:

        file.write(
            "Subject QC:\n"
        )

        file.write(
            result_df[
                "SUBJECT_QC"
            ]
            .value_counts()
            .to_string()
        )

        file.write(
            "\n\n"
        )


print()
print(
    "Results:"
)

print(
    RESULTS_CSV
)

print()
print(
    "Features:"
)

print(
    FEATURES_CSV
)

print()
print(
    "Errors:"
)

print(
    ERRORS_CSV
)

print()
print(
    "Summary:"
)

print(
    SUMMARY_TXT
)

print()
print(
    "FULL ADNI HIPPOCAMPUS PIPELINE COMPLETE!"
)