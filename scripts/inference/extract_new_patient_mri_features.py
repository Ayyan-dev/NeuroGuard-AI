"""
extract_new_patient_mri_features.py

NEUROGUARD AI - RAW NEW-PATIENT MRI FEATURE EXTRACTION
======================================================

Purpose
-------
Take one raw structural MRI in NIfTI format (.nii / .nii.gz) and
produce the exact eight hippocampal features required by the frozen
NeuroGuard MRI classifier.

Frozen processing sequence
--------------------------
1. Validate NIfTI MRI
2. Deterministic full-sampling rigid registration to MNI152
3. Deterministic affine registration to MNI152
4. Harvard-Oxford LEFT / RIGHT hippocampus localization
5. Extract fixed 35 x 51 x 35 hippocampus ROIs
6. MONAI preprocessing to 64 x 64 x 64
7. LEFT ROI -> U-Net normally
8. RIGHT ROI -> X-mirror -> U-Net -> flip prediction back
9. Atlas-aware class-wise component selection
10. Spatial engineering QC
11. Extract eight hippocampal features
12. Save JSON usable by run_new_patient_inference.py

IMPORTANT
---------
This code intentionally preserves the frozen MRI feature-generation
logic used by the NeuroGuard training pipeline.

No model is retrained.

PASS / REVIEW are engineering QC states, not medical diagnoses.

Research prototype only.
"""

from pathlib import Path
import argparse
import json
import sys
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


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCRIPTS_DIR = (
    PROJECT_ROOT
    / "scripts"
)

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(
        0,
        str(SCRIPTS_DIR),
    )


from hippocampus_unet3d import HippocampusUNet3D


# =============================================================================
# FROZEN RESOURCE PATHS
# =============================================================================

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


# =============================================================================
# OUTPUT PATHS
# =============================================================================

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "new_patient_mri"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# EXISTING FEATURE TABLE
# =============================================================================
#
# Used only when --compare-existing is supplied.
#

EXISTING_FEATURES_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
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
# REQUIRED MRI FEATURES
# =============================================================================

MRI_FEATURE_NAMES = [
    "LEFT_ANTERIOR_VOLUME",
    "LEFT_POSTERIOR_VOLUME",
    "LEFT_TOTAL_VOLUME",
    "RIGHT_ANTERIOR_VOLUME",
    "RIGHT_POSTERIOR_VOLUME",
    "RIGHT_TOTAL_VOLUME",
    "BILATERAL_HIPPOCAMPUS_VOLUME",
    "HIPPOCAMPUS_ASYMMETRY",
]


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


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 110)
    print(text)
    print("=" * 110)


def safe_float(value):

    try:

        value = float(value)

        if np.isnan(value):
            return None

        return value

    except Exception:

        return None


def validate_resources():

    missing = []

    for name, path in [
        (
            "MNI template",
            MNI_PATH,
        ),
        (
            "Harvard-Oxford hippocampus atlas",
            ATLAS_PATH,
        ),
        (
            "Hippocampus U-Net model",
            MODEL_PATH,
        ),
    ]:

        if not path.exists():

            missing.append(
                f"{name}: {path}"
            )

    if missing:

        raise FileNotFoundError(
            "Required NeuroGuard MRI resources are missing:\n"
            +
            "\n".join(
                missing
            )
        )


def validate_mri_path(
    path,
):

    path = Path(
        path
    ).resolve()

    if not path.exists():

        raise FileNotFoundError(
            f"MRI file does not exist:\n{path}"
        )

    if not path.is_file():

        raise ValueError(
            f"MRI path is not a file:\n{path}"
        )

    lower = path.name.lower()

    if not (
        lower.endswith(
            ".nii"
        )
        or
        lower.endswith(
            ".nii.gz"
        )
    ):

        raise ValueError(
            "MRI must be a .nii or .nii.gz NIfTI file."
        )

    return path


def safe_patient_id(
    patient_id,
):

    value = str(
        patient_id
    )

    for character in [
        "/",
        "\\",
        ":",
        "*",
        "?",
        '"',
        "<",
        ">",
        "|",
        " ",
    ]:

        value = value.replace(
            character,
            "_",
        )

    return value


# =============================================================================
# NORMALIZED REGISTRATION QC
# =============================================================================

def normalize_array(
    array,
):

    array = np.asarray(
        array,
        dtype=np.float32,
    )

    finite = np.isfinite(
        array
    )

    if not finite.any():

        return np.zeros_like(
            array
        )

    values = array[
        finite
    ]

    low = np.percentile(
        values,
        1,
    )

    high = np.percentile(
        values,
        99,
    )

    if high <= low:

        return np.zeros_like(
            array
        )

    array = np.clip(
        array,
        low,
        high,
    )

    array = (
        array
        -
        low
    ) / (
        high
        -
        low
        +
        1e-8
    )

    return array


def image_correlation(
    a,
    b,
):

    a = normalize_array(
        a
    ).reshape(
        -1
    )

    b = normalize_array(
        b
    ).reshape(
        -1
    )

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
        )[
            0,
            1
        ]
    )


def normalized_mad(
    a,
    b,
):

    a = normalize_array(
        a
    )

    b = normalize_array(
        b
    )

    return float(
        np.mean(
            np.abs(
                a
                -
                b
            )
        )
    )


# =============================================================================
# DETERMINISTIC MNI REGISTRATION
# =============================================================================

def register_to_mni(
    moving_path,
):

    fixed = sitk.ReadImage(
        str(
            MNI_PATH
        ),
        sitk.sitkFloat32,
    )

    moving = sitk.ReadImage(
        str(
            moving_path
        ),
        sitk.sitkFloat32,
    )


    # =========================================================================
    # RIGID REGISTRATION
    # =========================================================================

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
        [
            4,
            2,
            1,
        ]
    )

    rigid.SetSmoothingSigmasPerLevel(
        [
            2,
            1,
            0,
        ]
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


    # =========================================================================
    # AFFINE REGISTRATION
    # =========================================================================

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
        [
            4,
            2,
            1,
        ]
    )

    affine.SetSmoothingSigmasPerLevel(
        [
            2,
            1,
            0,
        ]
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


    # =========================================================================
    # FINAL COMPOSITE
    # =========================================================================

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
        (
            2,
            1,
            0,
        ),
    )

    registered_array = np.transpose(
        sitk.GetArrayFromImage(
            registered
        ),
        (
            2,
            1,
            0,
        ),
    )


    correlation = image_correlation(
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
        correlation,
        mad,
    )


# =============================================================================
# ROI EXTRACTION
# =============================================================================

def extract_fixed_roi(
    volume,
    center,
    target_size,
):

    center = np.round(
        center
    ).astype(
        int
    )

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
        source_start[0]:
        source_end[0],

        source_start[1]:
        source_end[1],

        source_start[2]:
        source_end[2],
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


    if (
        np.any(
            pad_before
        )
        or
        np.any(
            pad_after
        )
    ):

        crop = np.pad(
            crop,
            (
                (
                    int(
                        pad_before[
                            0
                        ]
                    ),
                    int(
                        pad_after[
                            0
                        ]
                    ),
                ),
                (
                    int(
                        pad_before[
                            1
                        ]
                    ),
                    int(
                        pad_after[
                            1
                        ]
                    ),
                ),
                (
                    int(
                        pad_before[
                            2
                        ]
                    ),
                    int(
                        pad_after[
                            2
                        ]
                    ),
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
            f"Unexpected ROI shape: {crop.shape}"
        )


    return (
        crop,
        start,
    )


# =============================================================================
# CENTER PAD
# =============================================================================

def center_pad_to_64(
    volume,
):

    target = np.array(
        FINAL_SHAPE,
        dtype=int,
    )

    shape = np.array(
        volume.shape,
        dtype=int,
    )

    diff = (
        target
        -
        shape
    )

    before = (
        diff // 2
    )

    after = (
        diff
        -
        before
    )


    return np.pad(
        volume,
        (
            (
                int(
                    before[
                        0
                    ]
                ),
                int(
                    after[
                        0
                    ]
                ),
            ),
            (
                int(
                    before[
                        1
                    ]
                ),
                int(
                    after[
                        1
                    ]
                ),
            ),
            (
                int(
                    before[
                        2
                    ]
                ),
                int(
                    after[
                        2
                    ]
                ),
            ),
        ),
        mode="constant",
    )


# =============================================================================
# BASIC QC HELPERS
# =============================================================================

def get_centroid(
    mask,
):

    coords = np.argwhere(
        mask > 0
    )

    if len(
        coords
    ) == 0:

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
        np.any(
            np.isnan(
                a
            )
        )
        or
        np.any(
            np.isnan(
                b
            )
        )
    ):

        return np.nan


    return float(
        np.linalg.norm(
            a
            -
            b
        )
    )


def binary_dice(
    a,
    b,
):

    a = (
        a > 0
    )

    b = (
        b > 0
    )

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


def component_metrics(
    mask,
):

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
            number + 1,
        ),
    )

    sizes = np.asarray(
        sizes
    )

    largest_fraction = float(
        sizes.max()
        /
        sizes.sum()
    )


    return (
        int(
            number
        ),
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
            labels
            ==
            component_id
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

        if np.isnan(
            distance
        ):

            distance = float(
                "inf"
            )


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
    ][
        4
    ]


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
            prediction
            ==
            class_id,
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

    binary = (
        prediction > 0
    )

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
            inside
            /
            foreground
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
        else
        "REVIEW"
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
            safe_float(
                centroid_dist
            ),

        "components":
            components,

        "largest_component_fraction":
            float(
                largest_fraction
            ),

        "atlas_overlap":
            float(
                overlap
            ),

        "near_atlas":
            float(
                near_atlas
            ),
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
            float(
                asymmetry
            ),
    }


# =============================================================================
# LOAD FROZEN U-NET
# =============================================================================

def load_unet():

    model = HippocampusUNet3D(
        in_channels=1,
        out_channels=3,
    ).to(
        device
    )


    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )


    model.load_state_dict(
        state_dict
    )

    model.eval()


    return model


# =============================================================================
# RUN U-NET
# =============================================================================

def run_unet(
    model,
    tensor,
):

    tensor = torch.as_tensor(
        tensor,
        dtype=torch.float32,
    )


    model_input = tensor.unsqueeze(
        0
    ).to(
        device
    )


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
        .astype(
            np.uint8
        ),

        probabilities[
            0
        ]
        .detach()
        .cpu()
        .numpy(),
    )


# =============================================================================
# MONAI ROI TRANSFORM
# =============================================================================

def build_roi_transform():

    return Compose(
        [
            LoadImaged(
                keys=[
                    "image"
                ],
                image_only=False,
            ),

            EnsureChannelFirstd(
                keys=[
                    "image"
                ],
            ),

            Orientationd(
                keys=[
                    "image"
                ],
                axcodes="RAS",
            ),

            Spacingd(
                keys=[
                    "image"
                ],
                pixdim=(
                    1.0,
                    1.0,
                    1.0,
                ),
                mode="bilinear",
            ),

            ScaleIntensityRangePercentilesd(
                keys=[
                    "image"
                ],
                lower=1,
                upper=99,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),

            ResizeWithPadOrCropd(
                keys=[
                    "image"
                ],
                spatial_size=FINAL_SHAPE,
                mode="constant",
            ),

            EnsureTyped(
                keys=[
                    "image"
                ],
                dtype=torch.float32,
            ),
        ]
    )


# =============================================================================
# PREPARE ATLAS
# =============================================================================

def prepare_atlas():

    atlas_img = nib.load(
        str(
            ATLAS_PATH
        )
    )

    atlas = atlas_img.get_fdata()


    coords = np.argwhere(
        atlas > 0
    )


    if len(
        coords
    ) == 0:

        raise RuntimeError(
            "Hippocampus atlas contains no foreground voxels."
        )


    world = nib.affines.apply_affine(
        atlas_img.affine,
        coords,
    )


    left_coords = coords[
        world[
            :,
            0
        ] < 0
    ]

    right_coords = coords[
        world[
            :,
            0
        ] > 0
    ]


    if (
        len(
            left_coords
        ) == 0
        or
        len(
            right_coords
        ) == 0
    ):

        raise RuntimeError(
            "Could not separate atlas into left/right hippocampus."
        )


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


    left_dilated = ndimage.binary_dilation(
        left_mask_64,
        iterations=DILATION_ITERATIONS,
    )

    right_dilated = ndimage.binary_dilation(
        right_mask_64,
        iterations=DILATION_ITERATIONS,
    )


    left_atlas_centroid = get_centroid(
        left_mask_64
    )

    right_atlas_centroid = get_centroid(
        right_mask_64
    )


    return {
        "atlas_img":
            atlas_img,

        "left_center":
            left_center,

        "right_center":
            right_center,

        "left_mask_64":
            left_mask_64,

        "right_mask_64":
            right_mask_64,

        "left_dilated":
            left_dilated,

        "right_dilated":
            right_dilated,

        "left_atlas_centroid":
            left_atlas_centroid,

        "right_atlas_centroid":
            right_atlas_centroid,
    }


# =============================================================================
# SAVE ROI
# =============================================================================

def save_roi(
    roi,
    start,
    path,
    mni_nib,
):

    affine = mni_nib.affine.copy()


    world_origin = nib.affines.apply_affine(
        mni_nib.affine,
        start,
    )


    affine[
        :3,
        3
    ] = world_origin


    image = nib.Nifti1Image(
        roi.astype(
            np.float32
        ),
        affine,
    )


    nib.save(
        image,
        str(
            path
        ),
    )


# =============================================================================
# PROCESS SINGLE RAW MRI
# =============================================================================

def extract_new_patient_mri_features(
    patient_id,
    mri_path,
    force_registration=False,
):

    start_time = time.time()


    validate_resources()


    patient_id = safe_patient_id(
        patient_id
    )


    mri_path = validate_mri_path(
        mri_path
    )


    # =========================================================================
    # CREATE PATIENT OUTPUT DIRECTORIES
    # =========================================================================

    patient_dir = (
        OUTPUT_ROOT
        /
        patient_id
    )

    registered_dir = (
        patient_dir
        /
        "registered"
    )

    roi_dir = (
        patient_dir
        /
        "rois"
    )

    raw_prediction_dir = (
        patient_dir
        /
        "raw_predictions"
    )

    final_prediction_dir = (
        patient_dir
        /
        "atlas_aware_predictions"
    )


    for directory in [
        patient_dir,
        registered_dir,
        roi_dir,
        raw_prediction_dir,
        final_prediction_dir,
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


    # =========================================================================
    # RESOURCE INITIALIZATION
    # =========================================================================

    heading(
        "INITIALIZING FROZEN MRI PIPELINE"
    )


    print(
        "Patient ID:",
        patient_id
    )


    print(
        "MRI:",
        mri_path
    )


    print(
        "Device:",
        device
    )


    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            )
        )


    print(
        "SimpleITK threads:",
        sitk.ProcessObject.GetGlobalDefaultNumberOfThreads(),
    )


    print(
        "Registration sampling:",
        "NONE / ALL ELIGIBLE VOXELS"
    )


    model = load_unet()


    print(
        "U-Net parameters:",
        sum(
            parameter.numel()
            for parameter
            in model.parameters()
        )
    )


    roi_transform = build_roi_transform()


    atlas_data = prepare_atlas()


    mni_nib = nib.load(
        str(
            MNI_PATH
        )
    )


    # =========================================================================
    # REGISTRATION
    # =========================================================================

    heading(
        "REGISTERING MRI TO MNI152"
    )


    registered_path = (
        registered_dir
        /
        f"{patient_id}_registered_to_mni.nii.gz"
    )


    if (
        registered_path.exists()
        and
        not force_registration
    ):

        print(
            "Using cached registration:"
        )

        print(
            registered_path
        )


        registered_img = nib.load(
            str(
                registered_path
            )
        )


        registered_array = (
            registered_img.get_fdata(
                dtype=np.float32
            )
        )


        rigid_metric = None
        affine_metric = None
        mni_corr = None
        mni_mad = None

        registration_source = (
            "CACHE"
        )


    else:

        print(
            "Running deterministic full-sampling registration..."
        )


        (
            registered_sitk,
            registered_array,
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


        registration_source = (
            "NEW"
        )


        print(
            "Registration saved:"
        )

        print(
            registered_path
        )


    print(
        "Rigid metric:",
        rigid_metric
    )


    print(
        "Affine metric:",
        affine_metric
    )


    print(
        "MNI correlation:",
        mni_corr
    )


    print(
        "MNI normalized MAD:",
        mni_mad
    )


    # =========================================================================
    # HIPPOCAMPUS ROIs
    # =========================================================================

    heading(
        "EXTRACTING LEFT / RIGHT HIPPOCAMPUS ROIS"
    )


    left_roi, left_start = extract_fixed_roi(
        registered_array,
        atlas_data[
            "left_center"
        ],
        TARGET_ROI_SHAPE,
    )


    right_roi, right_start = extract_fixed_roi(
        registered_array,
        atlas_data[
            "right_center"
        ],
        TARGET_ROI_SHAPE,
    )


    print(
        "Left ROI shape:",
        left_roi.shape
    )


    print(
        "Right ROI shape:",
        right_roi.shape
    )


    left_roi_path = (
        roi_dir
        /
        f"{patient_id}_left_roi.nii.gz"
    )


    right_roi_path = (
        roi_dir
        /
        f"{patient_id}_right_roi.nii.gz"
    )


    save_roi(
        left_roi,
        left_start,
        left_roi_path,
        mni_nib,
    )


    save_roi(
        right_roi,
        right_start,
        right_roi_path,
        mni_nib,
    )


    # =========================================================================
    # MONAI PREPROCESSING
    # =========================================================================

    heading(
        "MONAI HIPPOCAMPUS PREPROCESSING"
    )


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


    print(
        "Left tensor shape:",
        tuple(
            left_tensor.shape
        )
    )


    print(
        "Right tensor shape:",
        tuple(
            right_tensor.shape
        )
    )


    # =========================================================================
    # RIGHT MIRROR
    # =========================================================================

    right_tensor_mirrored = torch.flip(
        right_tensor,
        dims=[
            1
        ],
    )


    # =========================================================================
    # U-NET
    # =========================================================================

    heading(
        "RUNNING FROZEN HIPPOCAMPUS U-NET"
    )


    left_raw, _ = run_unet(
        model,
        left_tensor,
    )


    right_mirrored_raw, _ = run_unet(
        model,
        right_tensor_mirrored,
    )


    right_raw = np.flip(
        right_mirrored_raw,
        axis=0,
    ).copy()


    np.save(
        raw_prediction_dir
        /
        f"{patient_id}_left_raw.npy",
        left_raw,
    )


    np.save(
        raw_prediction_dir
        /
        f"{patient_id}_right_raw.npy",
        right_raw,
    )


    print(
        "Left raw foreground:",
        int(
            np.sum(
                left_raw > 0
            )
        )
    )


    print(
        "Right raw foreground:",
        int(
            np.sum(
                right_raw > 0
            )
        )
    )


    # =========================================================================
    # ATLAS-AWARE CLEANING
    # =========================================================================

    heading(
        "ATLAS-AWARE POSTPROCESSING"
    )


    left_final = atlas_aware_prediction(
        left_raw,
        atlas_data[
            "left_dilated"
        ],
        atlas_data[
            "left_atlas_centroid"
        ],
    )


    right_final = atlas_aware_prediction(
        right_raw,
        atlas_data[
            "right_dilated"
        ],
        atlas_data[
            "right_atlas_centroid"
        ],
    )


    np.save(
        final_prediction_dir
        /
        f"{patient_id}_left_atlas_aware.npy",
        left_final,
    )


    np.save(
        final_prediction_dir
        /
        f"{patient_id}_right_atlas_aware.npy",
        right_final,
    )


    # =========================================================================
    # SPATIAL QC
    # =========================================================================

    heading(
        "MRI SPATIAL QC"
    )


    left_qc = spatial_qc(
        left_final,
        atlas_data[
            "left_mask_64"
        ],
        atlas_data[
            "left_dilated"
        ],
        atlas_data[
            "left_atlas_centroid"
        ],
    )


    right_qc = spatial_qc(
        right_final,
        atlas_data[
            "right_mask_64"
        ],
        atlas_data[
            "right_dilated"
        ],
        atlas_data[
            "right_atlas_centroid"
        ],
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


    print(
        "Left QC:",
        left_qc[
            "qc"
        ]
    )


    print(
        "Left flags:",
        (
            ", ".join(
                left_qc[
                    "flags"
                ]
            )
            if left_qc[
                "flags"
            ]
            else "None"
        )
    )


    print(
        "Right QC:",
        right_qc[
            "qc"
        ]
    )


    print(
        "Right flags:",
        (
            ", ".join(
                right_qc[
                    "flags"
                ]
            )
            if right_qc[
                "flags"
            ]
            else "None"
        )
    )


    print(
        "Subject QC:",
        subject_qc
    )


    # =========================================================================
    # FEATURE EXTRACTION
    # =========================================================================

    heading(
        "EXTRACTING FROZEN MRI CLASSIFIER FEATURES"
    )


    features = extract_features(
        left_final,
        right_final,
    )


    for feature in MRI_FEATURE_NAMES:

        print(
            f"{feature}:",
            features[
                feature
            ]
        )


    elapsed = (
        time.time()
        -
        start_time
    )


    # =========================================================================
    # BUILD COMPLETE RESULT
    # =========================================================================

    result = {
        "patient_id":
            patient_id,

        "mri_path":
            str(
                mri_path
            ),

        "pipeline":
            (
                "Frozen NeuroGuard ADNI-to-MNI "
                "hippocampus feature pipeline"
            ),

        "registration":
            {
                "source":
                    registration_source,

                "registered_path":
                    str(
                        registered_path
                    ),

                "rigid_metric":
                    safe_float(
                        rigid_metric
                    ),

                "affine_metric":
                    safe_float(
                        affine_metric
                    ),

                "mni_correlation":
                    safe_float(
                        mni_corr
                    ),

                "mni_normalized_mad":
                    safe_float(
                        mni_mad
                    ),
            },

        "qc":
            {
                "subject_qc":
                    subject_qc,

                "left":
                    left_qc,

                "right":
                    right_qc,
            },

        "features":
            features,

        "artifacts":
            {
                "left_roi":
                    str(
                        left_roi_path
                    ),

                "right_roi":
                    str(
                        right_roi_path
                    ),

                "left_raw_prediction":
                    str(
                        raw_prediction_dir
                        /
                        f"{patient_id}_left_raw.npy"
                    ),

                "right_raw_prediction":
                    str(
                        raw_prediction_dir
                        /
                        f"{patient_id}_right_raw.npy"
                    ),

                "left_final_prediction":
                    str(
                        final_prediction_dir
                        /
                        f"{patient_id}_left_atlas_aware.npy"
                    ),

                "right_final_prediction":
                    str(
                        final_prediction_dir
                        /
                        f"{patient_id}_right_atlas_aware.npy"
                    ),
            },

        "runtime_seconds":
            float(
                elapsed
            ),

        "warning":
            (
                "PASS/REVIEW is engineering quality control. "
                "It is not a medical diagnosis."
            ),
    }


    return result


# =============================================================================
# SAVE OUTPUT FILES
# =============================================================================

def save_result(
    result,
):

    patient_id = result[
        "patient_id"
    ]


    patient_dir = (
        OUTPUT_ROOT
        /
        patient_id
    )


    complete_path = (
        patient_dir
        /
        f"{patient_id}_mri_processing_report.json"
    )


    feature_path = (
        patient_dir
        /
        f"{patient_id}_mri_features.json"
    )


    with open(
        complete_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
        )


    # -------------------------------------------------------------------------
    # IMPORTANT:
    # This second JSON contains ONLY the eight feature fields.
    #
    # It can be passed directly to:
    #
    # run_new_patient_inference.py --mri-features ...
    # -------------------------------------------------------------------------

    with open(
        feature_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result[
                "features"
            ],
            file,
            indent=2,
            ensure_ascii=False,
        )


    return (
        complete_path,
        feature_path,
    )


# =============================================================================
# COMPARE AGAINST EXISTING FROZEN FEATURES
# =============================================================================

def compare_existing_features(
    patient_id,
    new_features,
):

    heading(
        "COMPARING AGAINST EXISTING FROZEN FEATURES"
    )


    if not EXISTING_FEATURES_PATH.exists():

        print(
            "Existing feature CSV not found:"
        )

        print(
            EXISTING_FEATURES_PATH
        )

        return None


    existing_df = pd.read_csv(
        EXISTING_FEATURES_PATH
    )


    if "PTID" not in existing_df.columns:

        print(
            "Existing feature file does not contain PTID."
        )

        return None


    patient = existing_df[
        existing_df[
            "PTID"
        ].astype(
            str
        )
        ==
        str(
            patient_id
        )
    ]


    if len(
        patient
    ) == 0:

        print(
            f"No existing frozen feature row found for {patient_id}."
        )

        return None


    row = patient.iloc[
        0
    ]


    comparison = {}


    all_match = True


    for feature in MRI_FEATURE_NAMES:

        old_value = float(
            row[
                feature
            ]
        )

        new_value = float(
            new_features[
                feature
            ]
        )


        if feature == "HIPPOCAMPUS_ASYMMETRY":

            match = bool(
                np.isclose(
                    old_value,
                    new_value,
                    rtol=1e-8,
                    atol=1e-10,
                )
            )

        else:

            match = (
                int(
                    round(
                        old_value
                    )
                )
                ==
                int(
                    round(
                        new_value
                    )
                )
            )


        difference = (
            new_value
            -
            old_value
        )


        comparison[
            feature
        ] = {
            "existing":
                old_value,

            "new":
                new_value,

            "difference":
                difference,

            "match":
                match,
        }


        if not match:

            all_match = False


        print()
        print(
            feature
        )

        print(
            "  Existing:",
            old_value
        )

        print(
            "  New:",
            new_value
        )

        print(
            "  Difference:",
            difference
        )

        print(
            "  Match:",
            match
        )


    print()

    print(
        "ALL 8 FEATURES MATCH:",
        all_match
    )


    return {
        "patient_id":
            patient_id,

        "all_features_match":
            bool(
                all_match
            ),

        "comparison":
            comparison,
    }


# =============================================================================
# CLI
# =============================================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Extract NeuroGuard hippocampal MRI features "
            "from one raw NIfTI MRI."
        )
    )


    parser.add_argument(
        "--patient-id",
        required=True,
        help=(
            "Identifier for this MRI/patient."
        ),
    )


    parser.add_argument(
        "--mri",
        required=True,
        help=(
            "Path to .nii or .nii.gz MRI."
        ),
    )


    parser.add_argument(
        "--force-registration",
        action="store_true",
        help=(
            "Ignore any cached registered MRI and "
            "rerun deterministic registration."
        ),
    )


    parser.add_argument(
        "--compare-existing",
        action="store_true",
        help=(
            "Compare extracted features against the "
            "existing frozen hippocampus_features.csv row "
            "for the same PTID."
        ),
    )


    args = parser.parse_args()


    heading(
        "NEUROGUARD AI - RAW MRI FEATURE EXTRACTION"
    )


    try:

        result = extract_new_patient_mri_features(
            patient_id=args.patient_id,
            mri_path=args.mri,
            force_registration=args.force_registration,
        )


        processing_report_path, feature_path = save_result(
            result
        )


        comparison = None


        if args.compare_existing:

            comparison = compare_existing_features(
                patient_id=args.patient_id,
                new_features=result[
                    "features"
                ],
            )


            if comparison is not None:

                comparison_path = (
                    OUTPUT_ROOT
                    /
                    safe_patient_id(
                        args.patient_id
                    )
                    /
                    f"{safe_patient_id(args.patient_id)}"
                    "_feature_reproducibility.json"
                )


                with open(
                    comparison_path,
                    "w",
                    encoding="utf-8",
                ) as file:

                    json.dump(
                        comparison,
                        file,
                        indent=2,
                    )


                print()

                print(
                    "Reproducibility report:"
                )

                print(
                    comparison_path
                )


        heading(
            "RAW MRI FEATURE EXTRACTION COMPLETE"
        )


        print(
            "Patient:",
            result[
                "patient_id"
            ]
        )


        print(
            "MRI QC:",
            result[
                "qc"
            ][
                "subject_qc"
            ]
        )


        print(
            "Runtime:",
            f"{result['runtime_seconds']:.1f} sec"
        )


        print()


        print(
            "Processing report:"
        )

        print(
            processing_report_path
        )


        print()


        print(
            "MRI feature JSON:"
        )

        print(
            feature_path
        )


        print()


        print(
            "This MRI feature JSON can be passed directly to "
            "run_new_patient_inference.py."
        )


    except Exception as error:

        heading(
            "RAW MRI FEATURE EXTRACTION FAILED"
        )


        print(
            type(
                error
            ).__name__
            +
            ":"
        )


        print(
            error
        )


        print()


        traceback.print_exc()


        sys.exit(
            1
        )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":

    main()