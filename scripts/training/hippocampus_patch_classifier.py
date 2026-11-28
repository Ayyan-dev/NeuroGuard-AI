
"""
NEUROGUARD AI - HIPPOCAMPUS PATCH CLASSIFIER

Technique:
    Pretrained ResNet18 CNN embeddings
    + Left and right hippocampal MRI patches
    + Existing 8 volumetric features
    + SVM / Logistic Regression classifiers

Dataset:
    TRAIN: 268 patients
    VALIDATION: 58 patients
    TEST: NOT USED

Does not overwrite existing MRI models.

Run:
    python -u scripts/training/hippocampus_patch_classifier.py --audit
    python -u scripts/training/hippocampus_patch_classifier.py --train
"""

import argparse
import json
import random
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import timm

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"

SPLIT_PATH = (
    DATA / "mri_classifier" / "mri_classifier_split.csv"
)

ROI_ROOT = (
    DATA / "full_adni_hippocampus_pipeline" / "rois"
)

VOLUME_PATH = (
    DATA
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)

OUTPUT = (
    DATA
    / "mri_classifier"
    / "hippocampus_patch_cnn_experiment"
)

CACHE_PATH = OUTPUT / "pretrained_roi_embeddings.npz"

MODEL_NAME = "resnet18.a1_in1k"

IMAGE_SIZE = 224

CLASS_NAMES = ["CN", "MCI", "AD"]

VOLUME_FEATURES = [
    "LEFT_ANTERIOR_VOLUME",
    "LEFT_POSTERIOR_VOLUME",
    "LEFT_TOTAL_VOLUME",
    "RIGHT_ANTERIOR_VOLUME",
    "RIGHT_POSTERIOR_VOLUME",
    "RIGHT_TOTAL_VOLUME",
    "BILATERAL_HIPPOCAMPUS_VOLUME",
    "HIPPOCAMPUS_ASYMMETRY",
]


# ============================================================
# LOAD AND VERIFY DATASET
# ============================================================

def load_dataset():

    split = pd.read_csv(
        SPLIT_PATH,
        dtype={"PTID": str},
    )

    volumes = pd.read_csv(
        VOLUME_PATH,
        dtype={"PTID": str},
    )

    needed = {"PTID", "SPLIT", "DIAGNOSIS"}

    if not needed.issubset(split.columns):
        raise ValueError(
            f"Missing split columns: {needed - set(split.columns)}"
        )

    if not set(["PTID"] + VOLUME_FEATURES).issubset(
        volumes.columns
    ):
        raise ValueError(
            "Some original hippocampal volume columns are missing."
        )

    if (
        split["PTID"].duplicated().any()
        or volumes["PTID"].duplicated().any()
    ):
        raise ValueError("Duplicate patient IDs detected.")

    split["SPLIT"] = (
        split["SPLIT"].str.strip().str.upper()
    )

    split["DIAGNOSIS"] = (
        split["DIAGNOSIS"].str.strip().str.upper()
    )

    actual_counts = split["SPLIT"].value_counts().to_dict()

    expected_counts = {
        "TRAIN": 268,
        "VALIDATION": 58,
        "TEST": 58,
    }

    if actual_counts != expected_counts:
        raise ValueError(
            f"Unexpected patient split: {actual_counts}"
        )

    # Exclude TEST before accessing MRI images or features.
    df = split[
        split["SPLIT"].isin(["TRAIN", "VALIDATION"])
    ].copy()

    if not df["DIAGNOSIS"].isin(CLASS_NAMES).all():
        raise ValueError(
            "Unexpected diagnosis label."
        )

    df = df.merge(
        volumes[["PTID"] + VOLUME_FEATURES],
        on="PTID",
        how="left",
        validate="one_to_one",
    )

    if df[VOLUME_FEATURES].isna().all(axis=1).any():
        raise ValueError(
            "Some patients have no volume feature record."
        )

    missing = []

    for ptid in df["PTID"]:

        for side in ["left", "right"]:

            path = (
                ROI_ROOT
                / ptid
                / f"{ptid}_{side}_roi.nii.gz"
            )

            if not path.is_file():
                missing.append(str(path))

    print("\nNEUROGUARD MRI DATA AUDIT")
    print("Project:", ROOT)
    print("Patients:", len(df))

    print(
        "Split:",
        df["SPLIT"].value_counts().to_dict(),
    )

    print(
        "\nClass counts:\n",
        pd.crosstab(
            df["SPLIT"],
            df["DIAGNOSIS"],
        ),
    )

    print("Missing ROI files:", len(missing))

    if missing:
        raise FileNotFoundError(
            f"Missing ROI example: {missing[0]}"
        )

    print("TEST images: NOT USED")
    print("Existing MRI model: UNCHANGED")

    return df.reset_index(drop=True)


# ============================================================
# PREPARE MRI PATCH IMAGE
# ============================================================

def load_roi_image(path):

    image = nib.load(str(path))

    volume = np.asarray(
        image.dataobj,
        dtype=np.float32,
    ).squeeze()

    if volume.ndim != 3:
        raise ValueError(
            f"Invalid MRI dimensions: {volume.shape}"
        )

    if min(volume.shape) < 8:
        raise ValueError(
            f"MRI patch too small: {volume.shape}"
        )

    finite = volume[
        np.isfinite(volume)
    ]

    if finite.size < 100:
        raise ValueError(
            f"Insufficient MRI voxels: {path}"
        )

    nonzero = finite[finite != 0]

    reference = (
        nonzero
        if nonzero.size > 100
        else finite
    )

    low, high = np.percentile(
        reference,
        [1, 99],
    )

    if high - low < 1e-7:
        raise ValueError(
            f"Constant MRI intensity: {path}"
        )

    volume = np.nan_to_num(
        volume,
        nan=float(np.median(reference)),
        posinf=float(high),
        neginf=float(low),
    )

    volume = np.clip(
        (volume - low) / (high - low),
        0,
        1,
    )

    # Three central coronal slices of each ROI.
    channels = []

    for fraction in [0.35, 0.50, 0.65]:

        index = round(
            (volume.shape[1] - 1) * fraction
        )

        slice_array = volume[
            :,
            index,
            :
        ].T

        slice_image = Image.fromarray(
            (slice_array * 255).astype(np.uint8)
        )

        slice_image = slice_image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR,
        )

        channels.append(
            np.asarray(
                slice_image,
                dtype=np.float32,
            ) / 255.0
        )

    # Three MRI slices become three image channels.
    tensor = torch.from_numpy(
        np.stack(channels)
    )

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    return (tensor - mean) / std


# ============================================================
# BILATERAL HIPPOCAMPUS DATASET
# ============================================================

class HippocampusDataset(Dataset):

    def __init__(self, dataframe):
        self.ids = dataframe["PTID"].tolist()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):

        ptid = self.ids[index]

        left_path = (
            ROI_ROOT
            / ptid
            / f"{ptid}_left_roi.nii.gz"
        )

        right_path = (
            ROI_ROOT
            / ptid
            / f"{ptid}_right_roi.nii.gz"
        )

        left = load_roi_image(left_path)
        right = load_roi_image(right_path)

        return torch.stack([left, right]), ptid


# ============================================================
# PRETRAINED CNN FEATURE EXTRACTION
# ============================================================

def extract_cnn_features(df, batch_size):

    expected_ids = df["PTID"].tolist()

    if CACHE_PATH.is_file():

        cache = np.load(
            CACHE_PATH,
            allow_pickle=False,
        )

        cached_ids = (
            cache["ids"].astype(str).tolist()
        )

        features = cache[
            "embeddings"
        ].astype(np.float32)

        if (
            cached_ids != expected_ids
            or features.ndim != 2
            or not np.isfinite(features).all()
        ):
            raise ValueError(
                "Cached embeddings do not match this dataset. "
                "Delete pretrained_roi_embeddings.npz and rerun."
            )

        print(
            "Using cached pretrained CNN features:",
            features.shape,
        )

        return features

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("\nLoading pretrained ResNet18...")
    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=0,
    ).to(device)

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    dataset = HippocampusDataset(df)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    collected_features = []
    collected_ids = []

    with torch.inference_mode():

        for step, (images, ptids) in enumerate(
            loader,
            start=1,
        ):

            batch = images.shape[0]

            images = images.reshape(
                batch * 2,
                3,
                IMAGE_SIZE,
                IMAGE_SIZE,
            ).to(device)

            with torch.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                vectors = model(images)

            vectors = (
                vectors.float()
                .cpu()
                .numpy()
                .reshape(batch, 2, -1)
            )

            left_features = vectors[:, 0, :]
            right_features = vectors[:, 1, :]

            asymmetry = np.abs(
                left_features - right_features
            )

            combined = np.concatenate(
                [
                    left_features,
                    right_features,
                    asymmetry,
                ],
                axis=1,
            )

            collected_features.append(
                combined
            )

            collected_ids.extend(
                list(ptids)
            )

            if (
                step == 1
                or step % 5 == 0
                or step == len(loader)
            ):
                print(
                    f"Embedding batches: "
                    f"{step}/{len(loader)}",
                    flush=True,
                )

    features = np.concatenate(
        collected_features,
        axis=0,
    )

    if (
        collected_ids != expected_ids
        or not np.isfinite(features).all()
    ):
        raise RuntimeError(
            "Feature extraction consistency check failed."
        )

    np.savez_compressed(
        CACHE_PATH,
        ids=np.asarray(collected_ids),
        embeddings=features,
    )

    print(
        "\nExtracted CNN feature matrix:",
        features.shape,
    )

    return features


# ============================================================
# TRAIN AND COMPARE CLASSIFIERS
# ============================================================

def train_classifiers(df, cnn_features):

    volumes = df[VOLUME_FEATURES].apply(
        pd.to_numeric,
        errors="coerce",
    ).to_numpy(dtype=np.float32)

    train_mask = (
        df["SPLIT"] == "TRAIN"
    ).to_numpy()

    val_mask = (
        df["SPLIT"] == "VALIDATION"
    ).to_numpy()

    y_train = df.loc[
        train_mask,
        "DIAGNOSIS",
    ].to_numpy()

    y_val = df.loc[
        val_mask,
        "DIAGNOSIS",
    ].to_numpy()

    cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42,
    )

    # Two feature configurations.
    feature_sets = {
        "CNN_ROI": cnn_features,

        "CNN_ROI_PLUS_8_VOLUME": np.concatenate(
            [cnn_features, volumes],
            axis=1,
        ),
    }

    classifiers = {

        "LogisticRegression": (
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
            ),
            [0.01, 0.1, 1.0],
        ),

        "LinearSVM": (
            LinearSVC(
                class_weight="balanced",
                max_iter=5000,
            ),
            [0.001, 0.01, 0.1],
        ),

        "RBFSVM": (
            SVC(
                kernel="rbf",
                class_weight="balanced",
            ),
            [0.1, 1.0, 10.0],
        ),
    }

    results = []
    fitted_models = {}

    print("\nSTARTING TRAIN-ONLY CROSS-VALIDATION")

    for feature_name, matrix in feature_sets.items():

        X_train = matrix[train_mask]
        X_val = matrix[val_mask]

        for model_name, (classifier, c_values) in (
            classifiers.items()
        ):

            print(
                f"\nTraining {model_name}"
                f" with {feature_name}...",
                flush=True,
            )

            pipeline = Pipeline([
                (
                    "impute",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "scale",
                    StandardScaler(),
                ),
                (
                    "select",
                    SelectKBest(
                        score_func=f_classif,
                        k=64,
                    ),
                ),
                (
                    "classifier",
                    classifier,
                ),
            ])

            search = GridSearchCV(
                pipeline,
                param_grid={
                    "select__k": [
                        32,
                        64,
                        128,
                    ],
                    "classifier__C": c_values,
                },
                scoring="f1_macro",
                cv=cv,
                n_jobs=1,
                refit=True,
            )

            search.fit(
                X_train,
                y_train,
            )

            predictions = search.predict(
                X_val
            )

            record = {
                "features": feature_name,
                "classifier": model_name,

                "train_cv_macro_f1": round(
                    float(search.best_score_),
                    4,
                ),

                "validation_accuracy": round(
                    float(
                        accuracy_score(
                            y_val,
                            predictions,
                        )
                    ),
                    4,
                ),

                "validation_balanced_accuracy": round(
                    float(
                        balanced_accuracy_score(
                            y_val,
                            predictions,
                        )
                    ),
                    4,
                ),

                "validation_macro_f1": round(
                    float(
                        f1_score(
                            y_val,
                            predictions,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    4,
                ),

                "best_params": json.dumps(
                    search.best_params_
                ),
            }

            results.append(record)

            fitted_models[
                (feature_name, model_name)
            ] = search.best_estimator_

            print(record, flush=True)

    leaderboard = pd.DataFrame(
        results
    ).sort_values(
        "train_cv_macro_f1",
        ascending=False,
    ).reset_index(drop=True)

    leaderboard.to_csv(
        OUTPUT / "validation_leaderboard.csv",
        index=False,
    )

    # Select by TRAIN cross-validation, not TEST.
    best_row = leaderboard.iloc[0]

    best_features = best_row["features"]
    best_classifier = best_row["classifier"]

    best_model = fitted_models[
        (best_features, best_classifier)
    ]

    joblib.dump(
        {
            "model": best_model,
            "feature_set": best_features,
            "classifier": best_classifier,
            "backbone": MODEL_NAME,
            "volume_features": VOLUME_FEATURES,
            "class_names": CLASS_NAMES,
            "test_evaluated": False,
            "status": "DEVELOPMENT_ONLY_DO_NOT_DEPLOY",
        },
        OUTPUT / "best_development_model_DO_NOT_DEPLOY.joblib",
    )

    best_matrix = feature_sets[best_features]

    best_predictions = best_model.predict(
        best_matrix[val_mask]
    )

    matrix = confusion_matrix(
        y_val,
        best_predictions,
        labels=CLASS_NAMES,
    )

    pd.DataFrame(
        matrix,
        index=[
            f"TRUE_{name}"
            for name in CLASS_NAMES
        ],
        columns=[
            f"PRED_{name}"
            for name in CLASS_NAMES
        ],
    ).to_csv(
        OUTPUT / "best_validation_confusion_matrix.csv"
    )

    # Save comparison graph.
    try:
        import matplotlib.pyplot as plt

        graph_data = leaderboard.copy()

        graph_data["name"] = (
            graph_data["classifier"]
            + " / "
            + graph_data["features"]
        )

        metrics = [
            "validation_accuracy",
            "validation_balanced_accuracy",
            "validation_macro_f1",
        ]

        ax = (
            graph_data
            .set_index("name")[metrics]
            .mul(100)
            .plot.bar(figsize=(13, 6))
        )

        ax.set_ylim(0, 100)
        ax.set_ylabel("Validation score (%)")

        ax.set_title(
            "NeuroGuard - Pretrained Hippocampus CNN"
        )

        plt.xticks(
            rotation=30,
            ha="right",
        )

        plt.tight_layout()

        plt.savefig(
            OUTPUT / "validation_comparison.png",
            dpi=160,
        )

        plt.close()

    except Exception as error:
        print(
            "Could not save graph:",
            error,
        )

    print("\n========== FINAL RESULTS ==========")

    print(
        leaderboard.to_string(index=False)
    )

    print(
        "\nBEST TRAIN-CV MODEL:",
        best_classifier,
        "/",
        best_features,
    )

    print("\nResults saved in:")
    print(OUTPUT)

    print(
        "\nTEST not evaluated. "
        "Do not deploy this experimental model."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audit",
        action="store_true",
    )

    parser.add_argument(
        "--train",
        action="store_true",
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    if not (args.audit or args.train):
        parser.error(
            "Specify --audit or --train"
        )

    if args.batch < 1:
        parser.error(
            "Batch size must be positive."
        )

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    df = load_dataset()

    if args.train:

        OUTPUT.mkdir(
            parents=True,
            exist_ok=True,
        )

        cnn_features = extract_cnn_features(
            df,
            args.batch,
        )

        train_classifiers(
            df,
            cnn_features,
        )


if __name__ == "__main__":
    main()
