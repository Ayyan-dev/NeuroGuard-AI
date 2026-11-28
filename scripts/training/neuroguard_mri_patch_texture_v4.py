
"""NeuroGuard AI - MRI Patch Texture Training.

Uses cropped left/right hippocampal MRI patches.
Trains on TRAIN and evaluates on VALIDATION.
Does not use TEST or overwrite deployed models.

Run:
python -u scripts\training\neuroguard_mri_patch_texture_v4.py --train
"""

import argparse
import json
import warnings
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
import pandas as pd

from scipy.ndimage import gaussian_filter
from scipy.stats import skew, kurtosis

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "processed"

SPLITS = (
    BASE / "mri_classifier"
    / "mri_classifier_split.csv"
)

VOLUMES = (
    BASE / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)

ROIS = (
    BASE / "full_adni_hippocampus_pipeline"
    / "rois"
)

OUT = (
    BASE / "mri_classifier"
    / "mri_patch_texture_v4_experiment"
)

FEATURES = [
    "LEFT_ANTERIOR_VOLUME",
    "LEFT_POSTERIOR_VOLUME",
    "LEFT_TOTAL_VOLUME",
    "RIGHT_ANTERIOR_VOLUME",
    "RIGHT_POSTERIOR_VOLUME",
    "RIGHT_TOTAL_VOLUME",
    "BILATERAL_HIPPOCAMPUS_VOLUME",
    "HIPPOCAMPUS_ASYMMETRY",
]

LABELS = ["CN", "MCI", "AD"]


def load_development_data():
    for path in [SPLITS, VOLUMES]:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing required file: {path}"
            )

    df = pd.read_csv(
        SPLITS,
        dtype={"PTID": str},
    )

    required = {
        "PTID",
        "SPLIT",
        "DIAGNOSIS",
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Split CSV needs {sorted(required)}"
        )

    df["SPLIT"] = (
        df["SPLIT"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df["DIAGNOSIS"] = (
        df["DIAGNOSIS"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    if df["PTID"].duplicated().any():
        raise ValueError(
            "Repeated patient IDs in split CSV"
        )

    if not df["DIAGNOSIS"].isin(LABELS).all():
        raise ValueError(
            "Unexpected diagnosis label"
        )

    # TEST is excluded from all development.
    df = df[
        df["SPLIT"].isin(
            ["TRAIN", "VALIDATION"]
        )
    ].copy()

    volumes = pd.read_csv(
        VOLUMES,
        dtype={"PTID": str},
    )

    needed = ["PTID"] + FEATURES

    missing = [
        col
        for col in needed
        if col not in volumes.columns
    ]

    if missing:
        raise ValueError(
            f"Missing volume columns: {missing}"
        )

    if volumes["PTID"].duplicated().any():
        raise ValueError(
            "Repeated patient IDs in volume CSV"
        )

    df = df.merge(
        volumes[needed],
        on="PTID",
        how="left",
        validate="one_to_one",
    )

    if df[FEATURES].isna().all(axis=1).any():
        raise ValueError(
            "Some patients have no volume features"
        )

    return df


def patch_features(path, prefix):
    if not path.is_file():
        raise FileNotFoundError(str(path))

    image = nib.load(str(path))

    arr = np.asarray(
        image.dataobj,
        dtype=np.float32,
    )

    arr = np.squeeze(arr)

    if arr.ndim != 3 or min(arr.shape) < 8:
        raise ValueError(
            f"Invalid MRI patch shape: {arr.shape}"
        )

    finite = arr[np.isfinite(arr)]

    if finite.size < 200:
        raise ValueError(
            "MRI patch has insufficient voxels"
        )

    arr = np.nan_to_num(
        arr,
        nan=float(np.median(finite)),
        posinf=float(np.max(finite)),
        neginf=float(np.min(finite)),
    )

    low, high = np.percentile(
        arr,
        [1, 99],
    )

    if high - low < 1e-7:
        raise ValueError(
            "MRI patch is nearly constant"
        )

    # Per-patch intensity normalization.
    arr = np.clip(
        (arr - low) / (high - low),
        0,
        1,
    ).astype(np.float32)

    values = arr.ravel()
    features = {}

    def add(name, value):
        features[
            f"{prefix}_{name}"
        ] = float(value)

    def stats(name, data):
        data = np.asarray(
            data,
            dtype=np.float32,
        ).ravel()

        add(
            f"{name}_mean",
            np.mean(data),
        )
        add(
            f"{name}_std",
            np.std(data),
        )
        add(
            f"{name}_p10",
            np.percentile(data, 10),
        )
        add(
            f"{name}_p50",
            np.percentile(data, 50),
        )
        add(
            f"{name}_p90",
            np.percentile(data, 90),
        )

    # Intensity features.
    stats("intensity", values)

    add("skew", skew(values))
    add("kurtosis", kurtosis(values))

    hist = np.histogram(
        values,
        bins=24,
        range=(0, 1),
    )[0].astype(float)

    hist /= max(hist.sum(), 1)

    entropy = -(
        hist * np.log2(hist + 1e-12)
    ).sum()

    add("entropy", entropy)

    add(
        "fraction_dark",
        np.mean(values < 0.2),
    )

    add(
        "fraction_bright",
        np.mean(values > 0.8),
    )

    # Center-of-patch features.
    center = tuple(
        slice(n // 4, 3 * n // 4)
        for n in arr.shape
    )

    stats(
        "center",
        arr[center],
    )

    add(
        "center_minus_global_mean",
        np.mean(arr[center]) - np.mean(arr),
    )

    # Spatial neighborhood texture features.
    for axis in range(3):
        start = [slice(None)] * 3
        end = [slice(None)] * 3

        start[axis] = slice(None, -1)
        end[axis] = slice(1, None)

        left = arr[
            tuple(start)
        ].ravel()

        right = arr[
            tuple(end)
        ].ravel()

        difference = right - left

        add(
            f"axis{axis}_neighbor_diff",
            np.mean(np.abs(difference)),
        )

        add(
            f"axis{axis}_neighbor_diff_std",
            np.std(difference),
        )

        if (
            np.std(left) > 1e-8
            and np.std(right) > 1e-8
        ):
            correlation = np.corrcoef(
                left,
                right,
            )[0, 1]
        else:
            correlation = 0

        add(
            f"axis{axis}_neighbor_corr",
            correlation,
        )

    # Gradient features.
    gradients = np.gradient(arr)

    magnitude = np.sqrt(
        sum(g * g for g in gradients)
    )

    stats("gradient", magnitude)

    # Multi-scale texture features.
    for sigma in [1.0, 2.0]:
        smooth = gaussian_filter(
            arr,
            sigma=sigma,
        )

        stats(
            f"blur{sigma}",
            smooth,
        )

        stats(
            f"detail{sigma}",
            arr - smooth,
        )

    return features


def run():
    print(
        "Detected project root:",
        ROOT,
        flush=True,
    )

    print(
        "TRAIN + VALIDATION ONLY.",
        flush=True,
    )

    print(
        "TEST MRI images are NOT used.",
        flush=True,
    )

    df = load_development_data()

    print(
        "Patient counts:",
        df["SPLIT"].value_counts().to_dict(),
        flush=True,
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    extracted_rows = []
    errors = []

    print(
        "\nExtracting MRI patch texture features...",
        flush=True,
    )

    for index, patient in enumerate(
        df.itertuples(index=False),
        start=1,
    ):
        ptid = patient.PTID
        folder = ROIS / ptid

        try:
            row = {
                "PTID": ptid
            }

            for side in ["left", "right"]:
                filename = (
                    folder
                    / f"{ptid}_{side}_roi.nii.gz"
                )

                row.update(
                    patch_features(
                        filename,
                        side.upper(),
                    )
                )

            extracted_rows.append(row)

        except Exception as exc:
            errors.append(
                {
                    "PTID": ptid,
                    "error": str(exc),
                }
            )

        if (
            index == 1
            or index % 10 == 0
            or index == len(df)
        ):
            print(
                f"{index}/{len(df)} | "
                f"completed={len(extracted_rows)} | "
                f"failed={len(errors)}",
                flush=True,
            )

    error_file = (
        OUT / "feature_errors.json"
    )

    error_file.write_text(
        json.dumps(
            errors,
            indent=2,
        ),
        encoding="utf-8",
    )

    if len(extracted_rows) < 0.9 * len(df):
        raise RuntimeError(
            f"Only {len(extracted_rows)}/{len(df)} "
            "patients processed. "
            "Check feature_errors.json"
        )

    extracted = pd.DataFrame(
        extracted_rows
    )

    df = df.merge(
        extracted,
        on="PTID",
        how="inner",
        validate="one_to_one",
    )

    columns = (
        FEATURES
        + [
            col
            for col in extracted.columns
            if col != "PTID"
        ]
    )

    df[columns] = df[columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    df.to_csv(
        OUT / "development_features.csv",
        index=False,
    )

    train = df[
        df["SPLIT"] == "TRAIN"
    ]

    validation = df[
        df["SPLIT"] == "VALIDATION"
    ]

    if train.empty or validation.empty:
        raise RuntimeError(
            "Missing TRAIN or VALIDATION patients"
        )

    X_train = train[columns]
    y_train = train["DIAGNOSIS"]

    X_val = validation[columns]
    y_val = validation["DIAGNOSIS"]

    cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42,
    )

    k = min(
        30,
        len(columns),
    )

    # Three different classification techniques.
    models = {
        "RBF_SVM": Pipeline(
            [
                (
                    "fill",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "select",
                    SelectKBest(
                        f_classif,
                        k=k,
                    ),
                ),
                (
                    "scale",
                    StandardScaler(),
                ),
                (
                    "clf",
                    SVC(
                        C=2,
                        gamma="scale",
                        class_weight="balanced",
                    ),
                ),
            ]
        ),

        "ExtraTrees": Pipeline(
            [
                (
                    "fill",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "select",
                    SelectKBest(
                        f_classif,
                        k=k,
                    ),
                ),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=400,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),

        "LogisticRegression": Pipeline(
            [
                (
                    "fill",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "select",
                    SelectKBest(
                        f_classif,
                        k=k,
                    ),
                ),
                (
                    "scale",
                    StandardScaler(),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=3000,
                        C=0.3,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    leaderboard = []
    trained_models = {}

    for name, model in models.items():
        print(
            "\nTRAINING:",
            name,
            flush=True,
        )

        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore",
                RuntimeWarning,
            )

            scores = cross_val_score(
                model,
                X_train,
                y_train,
                cv=cv,
                scoring="f1_macro",
                n_jobs=1,
            )

            model.fit(
                X_train,
                y_train,
            )

        predictions = model.predict(
            X_val
        )

        result = {
            "model": name,

            "train_cv_macro_f1": round(
                float(scores.mean()),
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
                    )
                ),
                4,
            ),
        }

        leaderboard.append(result)

        trained_models[name] = model

        print(
            result,
            flush=True,
        )

        print(
            classification_report(
                y_val,
                predictions,
                labels=LABELS,
                zero_division=0,
            ),
            flush=True,
        )

    results = pd.DataFrame(
        leaderboard
    ).sort_values(
        "train_cv_macro_f1",
        ascending=False,
    )

    results.to_csv(
        OUT / "validation_leaderboard.csv",
        index=False,
    )

    # Select using TRAIN cross-validation,
    # not the TEST set.
    winner = results.iloc[0]["model"]

    package = {
        "model": trained_models[winner],
        "features": columns,
        "winner": winner,
        "labels": LABELS,
        "selection": (
            "TRAIN CV macro F1; "
            "TEST untouched"
        ),
    }

    joblib.dump(
        package,
        OUT / "development_best_model_DO_NOT_DEPLOY.joblib",
    )

    # Save comparison graph.
    try:
        import matplotlib.pyplot as plt

        metrics = [
            "validation_accuracy",
            "validation_balanced_accuracy",
            "validation_macro_f1",
        ]

        ax = (
            results
            .set_index("model")[metrics]
            .mul(100)
            .plot(
                kind="bar",
                figsize=(10, 5),
            )
        )

        ax.set_ylabel(
            "Validation score (%)"
        )

        ax.set_ylim(0, 100)

        ax.set_title(
            "MRI Patch Texture Model Comparison"
        )

        plt.xticks(rotation=0)
        plt.tight_layout()

        plt.savefig(
            OUT / "validation_model_comparison.png",
            dpi=170,
        )

        plt.close()

    except Exception as exc:
        print(
            "Graph could not be saved:",
            exc,
            flush=True,
        )

    print(
        "\n========== COMPLETE ==========",
        flush=True,
    )

    print(
        results.to_string(index=False),
        flush=True,
    )

    print(
        "\nBEST TRAIN-CV MODEL:",
        winner,
        flush=True,
    )

    print(
        "\nResults saved in:",
        OUT,
        flush=True,
    )

    print(
        "\nTEST was not used. "
        "Do not deploy this model yet.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.train:
        parser.error(
            "Run with --train"
        )

    run()
