
"""NeuroGuard AI: Frozen ViT Feature Experiment.

Uses existing MRI slice cache.
TRAIN-only cross-validation.
Reports VALIDATION results.
TEST is never evaluated.
Existing models are not changed.

Run:
python -u scripts\vit\neuroguard_vit_frozen_probe_v3.py
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "processed"

MANIFEST = (
    BASE / "mri_vit" / "patient_mri_manifest.csv"
)

SLICE_CACHE = (
    BASE / "mri_vit_pretrained_v2" / "slice_cache"
)

OUT = (
    BASE / "mri_vit_frozen_probe_v3"
)

MODEL_NAME = (
    "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
)

CLASSES = ["CN", "MCI", "AD"]

MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(3, 1, 1)


class CachedMRI(Dataset):

    def __init__(self, rows):
        self.rows = rows.reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):

        ptid = self.rows.iloc[i]["PTID"]

        file = SLICE_CACHE / f"{ptid}.npy"

        image = np.load(
            file,
            allow_pickle=False,
        )

        if image.shape != (3, 224, 224):
            raise ValueError(
                f"Unexpected cache dimensions: "
                f"{file}: {image.shape}"
            )

        tensor = (
            torch.from_numpy(image.copy()).float()
            / 255.0
        )

        return (tensor - MEAN) / STD, ptid


def main():

    if not MANIFEST.is_file():
        raise FileNotFoundError(
            f"Patient MRI manifest missing: {MANIFEST}"
        )

    df = pd.read_csv(
        MANIFEST,
        dtype=str,
    )

    needed = {"PTID", "SPLIT", "DIAGNOSIS"}

    if not needed.issubset(df.columns):
        raise ValueError(
            f"Missing manifest columns: "
            f"{needed - set(df.columns)}"
        )

    for col in needed:
        df[col] = df[col].astype(str).str.strip()

    df["SPLIT"] = df["SPLIT"].str.upper()
    df["DIAGNOSIS"] = df["DIAGNOSIS"].str.upper()

    if df.PTID.duplicated().any():
        raise ValueError(
            "Duplicate patient IDs in manifest"
        )

    dev = df.loc[
        df.SPLIT.isin(["TRAIN", "VALIDATION"])
    ].copy()

    expected_counts = {
        "TRAIN": 268,
        "VALIDATION": 58,
    }

    if dev.SPLIT.value_counts().to_dict() != expected_counts:
        raise ValueError(
            "Unexpected development split counts"
        )

    if not dev.DIAGNOSIS.isin(CLASSES).all():
        raise ValueError(
            "Unexpected diagnosis in development set"
        )

    missing = [
        ptid
        for ptid in dev.PTID
        if not (
            SLICE_CACHE / f"{ptid}.npy"
        ).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} slice caches missing. "
            f"First: {missing[0]}. "
            "Complete the earlier ViT cache first."
        )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Frozen pretrained ViT feature experiment",
        flush=True,
    )

    print(
        "TRAIN=268, VALIDATION=58; TEST is never opened",
        flush=True,
    )

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "CPU",
        flush=True,
    )

    feature_path = (
        OUT / "frozen_vit_embeddings.npz"
    )

    if feature_path.exists():

        print(
            "Loading cached frozen embeddings:",
            feature_path,
            flush=True,
        )

        data = np.load(
            feature_path,
            allow_pickle=False,
        )

        ids = data["ids"].astype(str)
        embeddings = data["embeddings"]

        if (
            len(ids) != len(dev)
            or set(ids) != set(dev.PTID)
        ):
            raise ValueError(
                "Embedding cache IDs do not match "
                "current development patients. "
                "Delete frozen_vit_embeddings.npz "
                "and rerun."
            )

    else:

        import timm

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(
            "Loading pretrained frozen ViT-Tiny...",
            flush=True,
        )

        model = timm.create_model(
            MODEL_NAME,
            pretrained=True,
            num_classes=0,
        ).to(device)

        model.eval()

        for parameter in model.parameters():
            parameter.requires_grad_(False)

        loader = DataLoader(
            CachedMRI(dev),
            batch_size=8
            if device.type == "cuda"
            else 2,
            shuffle=False,
            num_workers=0,
        )

        embeddings_list = []
        ids_list = []

        with torch.inference_mode():

            for idx, (images, ptids) in enumerate(
                loader,
                start=1,
            ):

                with torch.autocast(
                    "cuda",
                    dtype=torch.float16,
                    enabled=device.type == "cuda",
                ):

                    vectors = model(
                        images.to(device)
                    )

                embeddings_list.append(
                    vectors.float().cpu().numpy()
                )

                ids_list.extend(list(ptids))

                if (
                    idx == 1
                    or idx % 10 == 0
                    or idx == len(loader)
                ):
                    print(
                        f"Embedding batches "
                        f"{idx}/{len(loader)}",
                        flush=True,
                    )

        ids = np.asarray(ids_list)

        embeddings = np.vstack(
            embeddings_list
        )

        np.savez_compressed(
            feature_path,
            ids=ids,
            embeddings=embeddings,
        )

        print(
            "Embedding shape:",
            embeddings.shape,
            flush=True,
        )

    lookup = {
        str(ptid): row
        for row, ptid in enumerate(ids)
    }

    train = dev.loc[
        dev.SPLIT == "TRAIN"
    ].copy()

    validation = dev.loc[
        dev.SPLIT == "VALIDATION"
    ].copy()

    X_train = embeddings[
        [lookup[ptid] for ptid in train.PTID]
    ]

    X_val = embeddings[
        [lookup[ptid] for ptid in validation.PTID]
    ]

    y_train = train.DIAGNOSIS.to_numpy()
    y_val = validation.DIAGNOSIS.to_numpy()

    cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42,
    )

    candidates = {

        "LogisticRegression": (
            Pipeline([
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                    ),
                ),
            ]),
            {
                "clf__C": [
                    0.001, 0.01, 0.1, 1.0, 10.0
                ]
            },
        ),

        "RBF_SVM": (
            Pipeline([
                ("scale", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                    ),
                ),
            ]),
            {
                "clf__C": [
                    0.01, 0.1, 1.0, 10.0, 100.0
                ]
            },
        ),

        "Linear_SVM": (
            Pipeline([
                ("scale", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="linear",
                        class_weight="balanced",
                    ),
                ),
            ]),
            {
                "clf__C": [
                    0.0001, 0.001, 0.01, 0.1, 1.0
                ]
            },
        ),
    }

    results = []

    best_cv = -1.0
    best_name = ""
    best_estimator = None

    for name, (pipeline, params) in candidates.items():

        search = GridSearchCV(
            pipeline,
            params,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        )

        search.fit(
            X_train,
            y_train,
        )

        pred = search.predict(
            X_val
        )

        result = {
            "model": name,

            "train_cv_macro_f1": float(
                search.best_score_
            ),

            "validation_accuracy": float(
                accuracy_score(y_val, pred)
            ),

            "validation_balanced_accuracy": float(
                balanced_accuracy_score(y_val, pred)
            ),

            "validation_macro_f1": float(
                f1_score(
                    y_val,
                    pred,
                    average="macro",
                    zero_division=0,
                )
            ),

            "best_C": search.best_params_["clf__C"],
        }

        print(
            name,
            json.dumps(result),
            flush=True,
        )

        results.append(result)

        if search.best_score_ > best_cv:
            best_cv = search.best_score_
            best_name = name
            best_estimator = search.best_estimator_

    leaderboard = pd.DataFrame(
        results
    ).sort_values(
        "train_cv_macro_f1",
        ascending=False,
    )

    leaderboard.to_csv(
        OUT / "validation_leaderboard.csv",
        index=False,
    )

    joblib.dump(
        {
            "model": best_estimator,
            "type": "FROZEN_IMAGENET_VIT_PROBE",
            "classes": CLASSES,
            "architecture": MODEL_NAME,
            "note": (
                "Experimental only; TEST never evaluated; "
                "requires slice embedding extractor"
            ),
        },
        OUT / "development_best_model_DO_NOT_DEPLOY.joblib",
    )

    predictions = best_estimator.predict(
        X_val
    )

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=CLASSES,
    )

    pd.DataFrame(
        cm,
        index=[
            f"true_{x}"
            for x in CLASSES
        ],
        columns=[
            f"pred_{x}"
            for x in CLASSES
        ],
    ).to_csv(
        OUT / "best_validation_confusion_matrix.csv"
    )

    print(
        "\nBEST TRAIN-CV MODEL:",
        best_name,
        flush=True,
    )

    print(
        leaderboard.to_string(index=False),
        flush=True,
    )

    print(
        "\nConfusion matrix:\n",
        cm,
        flush=True,
    )

    print(
        "Results:",
        OUT,
        flush=True,
    )

    print(
        "TEST untouched. Do not deploy.",
        flush=True,
    )


if __name__ == "__main__":
    main()
