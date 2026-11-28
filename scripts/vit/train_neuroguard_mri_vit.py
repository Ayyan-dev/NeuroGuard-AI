"""
train_neuroguard_mri_vit.py

NEUROGUARD AI - 3D VISION TRANSFORMER MRI BRANCH
=================================================

Purpose
-------
Train and evaluate an additional 3D Vision Transformer MRI branch
for NeuroGuard AI.

IMPORTANT DESIGN RULES
----------------------
1. Uses the frozen 384-patient NeuroGuard split.
2. TRAIN patients are used for optimization.
3. VALIDATION patients are used for:
      - checkpoint selection
      - early stopping
4. TEST patients are used ONCE after training.
5. Existing NeuroGuard MRI classifier is NOT replaced.
6. Existing Decision Agent is NOT modified.
7. No TEST-set tuning.
8. Designed for NVIDIA RTX 2050 4 GB:
      - batch size 1
      - mixed precision
      - compact ViT
      - 96 x 96 x 96 MRI volumes

Output
------
models/best_neuroguard_mri_vit.pth

data/processed/mri_vit/
    patient_mri_manifest.csv
    training_history.csv
    validation_predictions.csv
    test_predictions.csv
    test_classification_report.txt
    evaluation_summary.json
    test_confusion_matrix.csv

Research prototype only.
"""

from pathlib import Path
import json
import random
import time
import warnings

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from monai.data import Dataset

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    ScaleIntensityRangePercentilesd,
    ResizeWithPadOrCropd,
    RandFlipd,
    RandGaussianNoised,
    RandScaleIntensityd,
    RandShiftIntensityd,
    EnsureTyped,
)

from monai.networks.nets import ViT

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_SEED = 42

CLASS_NAMES = [
    "CN",
    "MCI",
    "AD",
]

CLASS_TO_INDEX = {
    label: index
    for index, label
    in enumerate(CLASS_NAMES)
}

INDEX_TO_CLASS = {
    index: label
    for label, index
    in CLASS_TO_INDEX.items()
}


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

MAX_EPOCHS = 30

EARLY_STOPPING_PATIENCE = 7

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

BATCH_SIZE = 1

NUM_WORKERS = 0


# -----------------------------------------------------------------------------
# MRI input
# -----------------------------------------------------------------------------

IMAGE_SIZE = (
    96,
    96,
    96,
)


# -----------------------------------------------------------------------------
# Compact 3D ViT for RTX 2050 4 GB
# -----------------------------------------------------------------------------

PATCH_SIZE = (
    16,
    16,
    16,
)

HIDDEN_SIZE = 192

MLP_DIM = 384

NUM_LAYERS = 6

NUM_HEADS = 6

DROPOUT_RATE = 0.10


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


SPLIT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mri_classifier"
    / "mri_classifier_split.csv"
)


# Try the registered MRIs first because these are standardized to MNI space.
REGISTERED_SEARCH_ROOTS = [

    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline",

    PROJECT_ROOT
    / "data"
    / "processed"
    / "new_patient_mri",
]


# Original MRI folder fallback.
RAW_MRI_ROOT = (
    PROJECT_ROOT
    / "data"
    / "mri"
)


MODEL_DIR = (
    PROJECT_ROOT
    / "models"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


BEST_MODEL_PATH = (
    MODEL_DIR
    / "best_neuroguard_mri_vit.pth"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mri_vit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


MANIFEST_PATH = (
    OUTPUT_DIR
    / "patient_mri_manifest.csv"
)


HISTORY_PATH = (
    OUTPUT_DIR
    / "training_history.csv"
)


VALIDATION_PREDICTIONS_PATH = (
    OUTPUT_DIR
    / "validation_predictions.csv"
)


TEST_PREDICTIONS_PATH = (
    OUTPUT_DIR
    / "test_predictions.csv"
)


TEST_REPORT_PATH = (
    OUTPUT_DIR
    / "test_classification_report.txt"
)


TEST_CONFUSION_MATRIX_PATH = (
    OUTPUT_DIR
    / "test_confusion_matrix.csv"
)


SUMMARY_PATH = (
    OUTPUT_DIR
    / "evaluation_summary.json"
)


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 110)
    print(text)
    print("=" * 110)


def seed_everything(seed):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


def is_nifti(path):

    name = path.name.lower()

    return (
        name.endswith(".nii")
        or
        name.endswith(".nii.gz")
    )


# =============================================================================
# MRI PATH RESOLUTION
# =============================================================================

def index_nifti_files():

    heading(
        "INDEXING MRI FILES"
    )

    index = {}


    # =========================================================================
    # REGISTERED / PROCESSED MRI
    # =========================================================================

    for root in REGISTERED_SEARCH_ROOTS:

        if not root.exists():
            continue


        print(
            "Searching processed MRI root:",
            root
        )


        for path in root.rglob("*"):

            if (
                path.is_file()
                and
                is_nifti(
                    path
                )
            ):

                lower_name = path.name.lower()


                # Prefer files that explicitly look registered.
                priority = 0

                if (
                    "registered" in lower_name
                    or
                    "mni" in lower_name
                ):

                    priority = 3

                elif "roi" in lower_name:

                    # Do NOT use hippocampus ROI files for whole-brain ViT.
                    continue

                else:

                    priority = 1


                text = str(
                    path
                )


                # ADNI PTIDs use format DEMO_SUBJECT_001.
                parts = text.replace(
                    "\\",
                    "/",
                ).split(
                    "/"
                )


                for part in parts:

                    if (
                        len(
                            part
                        )
                        >= 10
                        and
                        "_S_"
                        in part
                    ):

                        ptid = part[
                            :10
                        ]


                        current = index.get(
                            ptid
                        )


                        if (
                            current is None
                            or
                            priority
                            >
                            current[
                                "priority"
                            ]
                        ):

                            index[
                                ptid
                            ] = {
                                "path":
                                    path,

                                "priority":
                                    priority,

                                "source":
                                    "PROCESSED",
                            }


    # =========================================================================
    # RAW MRI FALLBACK
    # =========================================================================

    if RAW_MRI_ROOT.exists():

        print(
            "Searching raw MRI root:",
            RAW_MRI_ROOT
        )


        for path in RAW_MRI_ROOT.rglob("*"):

            if not (
                path.is_file()
                and
                is_nifti(
                    path
                )
            ):

                continue


            text = str(
                path
            )


            for part in (
                text
                .replace(
                    "\\",
                    "/",
                )
                .split(
                    "/"
                )
            ):

                if (
                    len(
                        part
                    )
                    >= 10
                    and
                    "_S_"
                    in part
                ):

                    ptid = part[
                        :10
                    ]


                    if ptid not in index:

                        index[
                            ptid
                        ] = {
                            "path":
                                path,

                            "priority":
                                0,

                            "source":
                                "RAW",
                        }


    print(
        "Indexed unique PTIDs:",
        len(
            index
        )
    )


    return index


# =============================================================================
# BUILD PATIENT MRI MANIFEST
# =============================================================================

def build_manifest():

    if not SPLIT_PATH.exists():

        raise FileNotFoundError(
            f"Frozen split not found:\n{SPLIT_PATH}"
        )


    split_df = pd.read_csv(
        SPLIT_PATH
    )


    expected_columns = {
        "PTID",
        "DIAGNOSIS",
        "SPLIT",
    }


    missing = (
        expected_columns
        -
        set(
            split_df.columns
        )
    )


    if missing:

        raise RuntimeError(
            f"Split file missing columns: {sorted(missing)}"
        )


    if split_df[
        "PTID"
    ].duplicated().any():

        raise RuntimeError(
            "Frozen split contains duplicate PTIDs."
        )


    if len(
        split_df
    ) != 384:

        raise RuntimeError(
            f"Expected 384 frozen patients, found {len(split_df)}."
        )


    mri_index = index_nifti_files()


    rows = []

    missing_patients = []


    for _, row in split_df.iterrows():

        ptid = str(
            row[
                "PTID"
            ]
        )


        result = mri_index.get(
            ptid
        )


        if result is None:

            missing_patients.append(
                ptid
            )

            continue


        rows.append(
            {
                "PTID":
                    ptid,

                "DIAGNOSIS":
                    str(
                        row[
                            "DIAGNOSIS"
                        ]
                    ),

                "SPLIT":
                    str(
                        row[
                            "SPLIT"
                        ]
                    ),

                "MRI_PATH":
                    str(
                        result[
                            "path"
                        ]
                    ),

                "MRI_SOURCE":
                    result[
                        "source"
                    ],
            }
        )


    manifest = pd.DataFrame(
        rows
    )


    heading(
        "MRI MANIFEST"
    )


    print(
        "Resolved patients:",
        len(
            manifest
        )
    )


    print(
        "Missing patients:",
        len(
            missing_patients
        )
    )


    if missing_patients:

        print()

        print(
            "Missing PTIDs:"
        )

        for ptid in missing_patients:

            print(
                " ",
                ptid
            )


        raise RuntimeError(
            "Could not resolve MRI files for every frozen patient. "
            "Do not train ViT until the patient manifest is complete."
        )


    if manifest[
        "PTID"
    ].nunique() != 384:

        raise RuntimeError(
            "MRI manifest does not contain exactly 384 unique patients."
        )


    print()

    print(
        "Split counts:"
    )

    print(
        manifest[
            "SPLIT"
        ].value_counts()
    )


    print()

    print(
        "Diagnosis x split:"
    )

    print(
        pd.crosstab(
            manifest[
                "SPLIT"
            ],
            manifest[
                "DIAGNOSIS"
            ],
        )
    )


    print()

    print(
        "MRI source:"
    )

    print(
        manifest[
            "MRI_SOURCE"
        ].value_counts()
    )


    manifest.to_csv(
        MANIFEST_PATH,
        index=False,
    )


    return manifest


# =============================================================================
# MONAI TRANSFORMS
# =============================================================================

def build_train_transform():

    return Compose(
        [
            LoadImaged(
                keys=[
                    "image"
                ],
                image_only=True,
            ),

            EnsureChannelFirstd(
                keys=[
                    "image"
                ]
            ),

            Orientationd(
                keys=[
                    "image"
                ],
                axcodes="RAS",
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
                spatial_size=IMAGE_SIZE,
                mode="constant",
            ),

            RandFlipd(
                keys=[
                    "image"
                ],
                prob=0.5,
                spatial_axis=0,
            ),

            RandGaussianNoised(
                keys=[
                    "image"
                ],
                prob=0.15,
                mean=0.0,
                std=0.01,
            ),

            RandScaleIntensityd(
                keys=[
                    "image"
                ],
                factors=0.10,
                prob=0.20,
            ),

            RandShiftIntensityd(
                keys=[
                    "image"
                ],
                offsets=0.10,
                prob=0.20,
            ),

            EnsureTyped(
                keys=[
                    "image"
                ],
                dtype=torch.float32,
            ),
        ]
    )


def build_eval_transform():

    return Compose(
        [
            LoadImaged(
                keys=[
                    "image"
                ],
                image_only=True,
            ),

            EnsureChannelFirstd(
                keys=[
                    "image"
                ]
            ),

            Orientationd(
                keys=[
                    "image"
                ],
                axcodes="RAS",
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
                spatial_size=IMAGE_SIZE,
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
# DATASET
# =============================================================================

def dataframe_to_monai_records(
    dataframe,
):

    records = []


    for _, row in dataframe.iterrows():

        diagnosis = str(
            row[
                "DIAGNOSIS"
            ]
        )


        records.append(
            {
                "image":
                    row[
                        "MRI_PATH"
                    ],

                "label":
                    int(
                        CLASS_TO_INDEX[
                            diagnosis
                        ]
                    ),

                "ptid":
                    str(
                        row[
                            "PTID"
                        ]
                    ),
            }
        )


    return records


# =============================================================================
# MODEL
# =============================================================================

def create_model():

    model = ViT(
        in_channels=1,

        img_size=IMAGE_SIZE,

        patch_size=PATCH_SIZE,

        hidden_size=HIDDEN_SIZE,

        mlp_dim=MLP_DIM,

        num_layers=NUM_LAYERS,

        num_heads=NUM_HEADS,

        proj_type="conv",

        pos_embed_type="learnable",

        classification=True,

        num_classes=len(
            CLASS_NAMES
        ),

        dropout_rate=DROPOUT_RATE,

        spatial_dims=3,
    )


    return model


# =============================================================================
# EXTRACT LOGITS
# =============================================================================

def get_logits(
    model_output,
):

    # MONAI ViT may return:
    # logits
    #
    # OR:
    # (logits, hidden_states)

    if isinstance(
        model_output,
        tuple,
    ):

        return model_output[
            0
        ]


    return model_output


# =============================================================================
# CLASS WEIGHTS
# =============================================================================

def calculate_class_weights(
    train_dataframe,
    device,
):

    counts = (
        train_dataframe[
            "DIAGNOSIS"
        ]
        .value_counts()
    )


    total = len(
        train_dataframe
    )


    weights = []


    for label in CLASS_NAMES:

        count = int(
            counts.get(
                label,
                0,
            )
        )


        if count == 0:

            raise RuntimeError(
                f"No TRAIN patients for class {label}."
            )


        weight = (
            total
            /
            (
                len(
                    CLASS_NAMES
                )
                *
                count
            )
        )


        weights.append(
            weight
        )


    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )


    return weights


# =============================================================================
# METRICS
# =============================================================================

def calculate_metrics(
    y_true,
    y_pred,
):

    return {
        "accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "macro_precision":
            float(
                precision_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "macro_recall":
            float(
                recall_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "macro_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "weighted_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0,
                )
            ),
    }


# =============================================================================
# EVALUATION LOOP
# =============================================================================

def evaluate_model(
    model,
    loader,
    device,
    criterion,
    split_name,
):

    model.eval()


    total_loss = 0.0

    y_true = []

    y_pred = []

    rows = []


    with torch.no_grad():

        for batch in loader:

            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True,
            )


            labels = batch[
                "label"
            ].to(
                device
            )


            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(
                    device.type
                    ==
                    "cuda"
                ),
            ):

                output = model(
                    images
                )

                logits = get_logits(
                    output
                )

                loss = criterion(
                    logits,
                    labels,
                )


            probabilities = torch.softmax(
                logits,
                dim=1,
            )


            predictions = torch.argmax(
                probabilities,
                dim=1,
            )


            total_loss += float(
                loss.item()
            )


            true_index = int(
                labels.item()
            )

            predicted_index = int(
                predictions.item()
            )


            y_true.append(
                true_index
            )

            y_pred.append(
                predicted_index
            )


            ptid_value = batch[
                "ptid"
            ]


            if isinstance(
                ptid_value,
                list,
            ):

                ptid = str(
                    ptid_value[
                        0
                    ]
                )

            else:

                ptid = str(
                    ptid_value
                )


            probability_values = (
                probabilities[
                    0
                ]
                .detach()
                .cpu()
                .numpy()
            )


            rows.append(
                {
                    "PTID":
                        ptid,

                    "TRUE":
                        INDEX_TO_CLASS[
                            true_index
                        ],

                    "PREDICTION":
                        INDEX_TO_CLASS[
                            predicted_index
                        ],

                    "P_CN":
                        float(
                            probability_values[
                                CLASS_TO_INDEX[
                                    "CN"
                                ]
                            ]
                        ),

                    "P_MCI":
                        float(
                            probability_values[
                                CLASS_TO_INDEX[
                                    "MCI"
                                ]
                            ]
                        ),

                    "P_AD":
                        float(
                            probability_values[
                                CLASS_TO_INDEX[
                                    "AD"
                                ]
                            ]
                        ),
                }
            )


    mean_loss = (
        total_loss
        /
        max(
            len(
                loader
            ),
            1,
        )
    )


    metrics = calculate_metrics(
        y_true,
        y_pred,
    )


    metrics[
        "loss"
    ] = float(
        mean_loss
    )


    predictions_df = pd.DataFrame(
        rows
    )


    print()

    print(
        f"{split_name} loss:",
        f"{mean_loss:.4f}"
    )


    print(
        f"{split_name} accuracy:",
        f"{metrics['accuracy']:.4f}"
    )


    print(
        f"{split_name} balanced accuracy:",
        f"{metrics['balanced_accuracy']:.4f}"
    )


    print(
        f"{split_name} macro F1:",
        f"{metrics['macro_f1']:.4f}"
    )


    return (
        metrics,
        predictions_df,
        y_true,
        y_pred,
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
    )


    seed_everything(
        RANDOM_SEED
    )


    heading(
        "NEUROGUARD AI - 3D VISION TRANSFORMER"
    )


    print(
        "PyTorch:",
        torch.__version__
    )


    print(
        "CUDA available:",
        torch.cuda.is_available()
    )


    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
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
        "Image size:",
        IMAGE_SIZE
    )


    print(
        "Patch size:",
        PATCH_SIZE
    )


    # =========================================================================
    # MANIFEST
    # =========================================================================

    manifest = build_manifest()


    train_df = manifest[
        manifest[
            "SPLIT"
        ]
        ==
        "TRAIN"
    ].copy()


    validation_df = manifest[
        manifest[
            "SPLIT"
        ]
        ==
        "VALIDATION"
    ].copy()


    test_df = manifest[
        manifest[
            "SPLIT"
        ]
        ==
        "TEST"
    ].copy()


    if (
        len(
            train_df
        )
        !=
        268
        or
        len(
            validation_df
        )
        !=
        58
        or
        len(
            test_df
        )
        !=
        58
    ):

        raise RuntimeError(
            "Frozen split counts changed unexpectedly."
        )


    # =========================================================================
    # DATASETS
    # =========================================================================

    heading(
        "BUILDING VIT DATASETS"
    )


    train_dataset = Dataset(
        data=dataframe_to_monai_records(
            train_df
        ),
        transform=build_train_transform(),
    )


    validation_dataset = Dataset(
        data=dataframe_to_monai_records(
            validation_df
        ),
        transform=build_eval_transform(),
    )


    test_dataset = Dataset(
        data=dataframe_to_monai_records(
            test_df
        ),
        transform=build_eval_transform(),
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


    print(
        "TRAIN:",
        len(
            train_dataset
        )
    )


    print(
        "VALIDATION:",
        len(
            validation_dataset
        )
    )


    print(
        "TEST:",
        len(
            test_dataset
        )
    )


    # =========================================================================
    # MODEL
    # =========================================================================

    heading(
        "CREATING COMPACT 3D VIT"
    )


    model = create_model().to(
        device
    )


    parameter_count = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )


    trainable_parameter_count = sum(
        parameter.numel()
        for parameter
        in model.parameters()
        if parameter.requires_grad
    )


    print(
        "Parameters:",
        f"{parameter_count:,}"
    )


    print(
        "Trainable parameters:",
        f"{trainable_parameter_count:,}"
    )


    # =========================================================================
    # LOSS
    # =========================================================================

    class_weights = calculate_class_weights(
        train_df,
        device,
    )


    print(
        "Class weights:"
    )


    for label, weight in zip(
        CLASS_NAMES,
        class_weights.detach().cpu().tolist(),
    ):

        print(
            f"  {label}: {weight:.4f}"
        )


    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        )
    )


    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(
            device.type
            ==
            "cuda"
        ),
    )


    # =========================================================================
    # TRAIN
    # =========================================================================

    heading(
        "TRAINING 3D VIT"
    )


    best_validation_f1 = -1.0

    best_epoch = None

    epochs_without_improvement = 0

    history = []


    training_start = time.time()


    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        epoch_start = time.time()


        model.train()


        running_loss = 0.0

        train_true = []

        train_pred = []


        for batch_index, batch in enumerate(
            train_loader,
            start=1,
        ):

            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True,
            )


            labels = batch[
                "label"
            ].to(
                device
            )


            optimizer.zero_grad(
                set_to_none=True
            )


            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(
                    device.type
                    ==
                    "cuda"
                ),
            ):

                output = model(
                    images
                )


                logits = get_logits(
                    output
                )


                loss = criterion(
                    logits,
                    labels,
                )


            scaler.scale(
                loss
            ).backward()


            scaler.unscale_(
                optimizer
            )


            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )


            scaler.step(
                optimizer
            )


            scaler.update()


            running_loss += float(
                loss.item()
            )


            predictions = torch.argmax(
                logits,
                dim=1,
            )


            train_true.append(
                int(
                    labels.item()
                )
            )


            train_pred.append(
                int(
                    predictions.item()
                )
            )


            if (
                batch_index % 50 == 0
                or
                batch_index
                ==
                len(
                    train_loader
                )
            ):

                print(
                    f"Epoch {epoch:02d} "
                    f"[{batch_index:03d}/{len(train_loader)}] "
                    f"Loss={loss.item():.4f}"
                )


        train_loss = (
            running_loss
            /
            len(
                train_loader
            )
        )


        train_metrics = calculate_metrics(
            train_true,
            train_pred,
        )


        (
            validation_metrics,
            validation_predictions_df,
            _,
            _,
        ) = evaluate_model(
            model=model,
            loader=validation_loader,
            device=device,
            criterion=criterion,
            split_name="VALIDATION",
        )


        current_f1 = validation_metrics[
            "macro_f1"
        ]


        scheduler.step(
            current_f1
        )


        current_lr = optimizer.param_groups[
            0
        ][
            "lr"
        ]


        epoch_seconds = (
            time.time()
            -
            epoch_start
        )


        history.append(
            {
                "EPOCH":
                    epoch,

                "TRAIN_LOSS":
                    train_loss,

                "TRAIN_ACCURACY":
                    train_metrics[
                        "accuracy"
                    ],

                "TRAIN_BALANCED_ACCURACY":
                    train_metrics[
                        "balanced_accuracy"
                    ],

                "TRAIN_MACRO_F1":
                    train_metrics[
                        "macro_f1"
                    ],

                "VAL_LOSS":
                    validation_metrics[
                        "loss"
                    ],

                "VAL_ACCURACY":
                    validation_metrics[
                        "accuracy"
                    ],

                "VAL_BALANCED_ACCURACY":
                    validation_metrics[
                        "balanced_accuracy"
                    ],

                "VAL_MACRO_F1":
                    validation_metrics[
                        "macro_f1"
                    ],

                "LEARNING_RATE":
                    current_lr,

                "SECONDS":
                    epoch_seconds,
            }
        )


        pd.DataFrame(
            history
        ).to_csv(
            HISTORY_PATH,
            index=False,
        )


        print()

        print(
            f"EPOCH {epoch:02d} SUMMARY"
        )


        print(
            f"Train Loss:       {train_loss:.4f}"
        )


        print(
            f"Train Accuracy:   {train_metrics['accuracy']:.4f}"
        )


        print(
            f"Train Macro F1:   {train_metrics['macro_f1']:.4f}"
        )


        print(
            f"Val Loss:         {validation_metrics['loss']:.4f}"
        )


        print(
            f"Val Accuracy:     {validation_metrics['accuracy']:.4f}"
        )


        print(
            f"Val Balanced Acc: {validation_metrics['balanced_accuracy']:.4f}"
        )


        print(
            f"Val Macro F1:     {validation_metrics['macro_f1']:.4f}"
        )


        print(
            f"Learning Rate:    {current_lr:.8f}"
        )


        # =====================================================================
        # SAVE BEST VALIDATION MODEL
        # =====================================================================

        if current_f1 > best_validation_f1:

            best_validation_f1 = current_f1

            best_epoch = epoch

            epochs_without_improvement = 0


            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "architecture":
                        "MONAI_3D_ViT",

                    "image_size":
                        IMAGE_SIZE,

                    "patch_size":
                        PATCH_SIZE,

                    "hidden_size":
                        HIDDEN_SIZE,

                    "mlp_dim":
                        MLP_DIM,

                    "num_layers":
                        NUM_LAYERS,

                    "num_heads":
                        NUM_HEADS,

                    "dropout_rate":
                        DROPOUT_RATE,

                    "class_names":
                        CLASS_NAMES,

                    "class_to_index":
                        CLASS_TO_INDEX,

                    "best_epoch":
                        best_epoch,

                    "best_validation_macro_f1":
                        best_validation_f1,

                    "random_seed":
                        RANDOM_SEED,

                    "split_path":
                        str(
                            SPLIT_PATH
                        ),

                    "test_used_for_training":
                        False,
                },

                BEST_MODEL_PATH,
            )


            validation_predictions_df.to_csv(
                VALIDATION_PREDICTIONS_PATH,
                index=False,
            )


            print()

            print(
                "BEST MODEL SAVED"
            )


            print(
                BEST_MODEL_PATH
            )


        else:

            epochs_without_improvement += 1


            print()

            print(
                "No validation improvement:",
                epochs_without_improvement,
                "/",
                EARLY_STOPPING_PATIENCE,
            )


        if (
            epochs_without_improvement
            >=
            EARLY_STOPPING_PATIENCE
        ):

            print()

            print(
                "EARLY STOPPING"
            )

            break


        if torch.cuda.is_available():

            torch.cuda.empty_cache()


    training_seconds = (
        time.time()
        -
        training_start
    )


    # =========================================================================
    # FREEZE / LOAD BEST CHECKPOINT
    # =========================================================================

    heading(
        "LOADING BEST FROZEN VIT"
    )


    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=device,
        weights_only=False,
    )


    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )


    model.eval()


    print(
        "Best epoch:",
        checkpoint[
            "best_epoch"
        ]
    )


    print(
        "Best validation macro F1:",
        checkpoint[
            "best_validation_macro_f1"
        ]
    )


    # =========================================================================
    # FINAL HELD-OUT TEST
    # =========================================================================

    heading(
        "FINAL HELD-OUT TEST EVALUATION"
    )


    print(
        "The 58 TEST patients are being evaluated now."
    )


    print(
        "They were not used for training or checkpoint selection."
    )


    (
        test_metrics,
        test_predictions_df,
        test_true,
        test_pred,
    ) = evaluate_model(
        model=model,
        loader=test_loader,
        device=device,
        criterion=criterion,
        split_name="TEST",
    )


    test_predictions_df.to_csv(
        TEST_PREDICTIONS_PATH,
        index=False,
    )


    # =========================================================================
    # CLASSIFICATION REPORT
    # =========================================================================

    report_text = classification_report(
        test_true,
        test_pred,
        labels=[
            0,
            1,
            2,
        ],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )


    print()

    print(
        "CLASSIFICATION REPORT"
    )


    print(
        report_text
    )


    TEST_REPORT_PATH.write_text(
        report_text,
        encoding="utf-8",
    )


    # =========================================================================
    # CONFUSION MATRIX
    # =========================================================================

    matrix = confusion_matrix(
        test_true,
        test_pred,
        labels=[
            0,
            1,
            2,
        ],
    )


    matrix_df = pd.DataFrame(
        matrix,
        index=[
            f"TRUE_{label}"
            for label
            in CLASS_NAMES
        ],
        columns=[
            f"PRED_{label}"
            for label
            in CLASS_NAMES
        ],
    )


    print()

    print(
        "CONFUSION MATRIX"
    )


    print(
        matrix_df
    )


    matrix_df.to_csv(
        TEST_CONFUSION_MATRIX_PATH
    )


    # =========================================================================
    # SUMMARY
    # =========================================================================

    summary = {
        "model":
            "MONAI Compact 3D Vision Transformer",

        "purpose":
            (
                "Additional NeuroGuard MRI deep-learning branch. "
                "Does not replace existing frozen MRI classifier."
            ),

        "device":
            str(
                device
            ),

        "gpu":
            (
                torch.cuda.get_device_name(
                    0
                )
                if torch.cuda.is_available()
                else None
            ),

        "parameter_count":
            int(
                parameter_count
            ),

        "image_size":
            list(
                IMAGE_SIZE
            ),

        "patch_size":
            list(
                PATCH_SIZE
            ),

        "hidden_size":
            HIDDEN_SIZE,

        "mlp_dim":
            MLP_DIM,

        "num_layers":
            NUM_LAYERS,

        "num_heads":
            NUM_HEADS,

        "train_patients":
            int(
                len(
                    train_df
                )
            ),

        "validation_patients":
            int(
                len(
                    validation_df
                )
            ),

        "test_patients":
            int(
                len(
                    test_df
                )
            ),

        "best_epoch":
            int(
                checkpoint[
                    "best_epoch"
                ]
            ),

        "best_validation_macro_f1":
            float(
                checkpoint[
                    "best_validation_macro_f1"
                ]
            ),

        "test_metrics":
            test_metrics,

        "training_seconds":
            float(
                training_seconds
            ),

        "random_seed":
            RANDOM_SEED,

        "test_set_used_for_model_selection":
            False,

        "existing_neuroguard_models_modified":
            False,
    }


    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )


    # =========================================================================
    # FINAL
    # =========================================================================

    heading(
        "NEUROGUARD MRI VIT COMPLETE"
    )


    print(
        "Best model:"
    )

    print(
        BEST_MODEL_PATH
    )


    print()

    print(
        "Training history:"
    )

    print(
        HISTORY_PATH
    )


    print()

    print(
        "Test predictions:"
    )

    print(
        TEST_PREDICTIONS_PATH
    )


    print()

    print(
        "Test classification report:"
    )

    print(
        TEST_REPORT_PATH
    )


    print()

    print(
        "Test confusion matrix:"
    )

    print(
        TEST_CONFUSION_MATRIX_PATH
    )


    print()

    print(
        "Evaluation summary:"
    )

    print(
        SUMMARY_PATH
    )


    print()

    print(
        "Existing NeuroGuard models were not modified."
    )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":

    main()