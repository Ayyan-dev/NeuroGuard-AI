
"""NeuroGuard MRI-only atlas label-map shape experiment.

Read-only source data; TRAIN and VALIDATION only. TEST never loaded.
Labels 1 and 2 are treated as arbitrary IDs, not anatomical names.
All geometric measurements use the 64^3 array grid, not mm or mm^3.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"

SPLIT = DATA / "mri_classifier" / "mri_classifier_split.csv"

VOLUMES = (
    DATA
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)

MAPS = (
    DATA
    / "full_adni_hippocampus_pipeline"
    / "atlas_aware_predictions"
)

OUT = (
    DATA
    / "mri_classifier"
    / "atlas_shape_v5_experiment"
)

ORIGINAL = [
    "LEFT_ANTERIOR_VOLUME",
    "LEFT_POSTERIOR_VOLUME",
    "LEFT_TOTAL_VOLUME",
    "RIGHT_ANTERIOR_VOLUME",
    "RIGHT_POSTERIOR_VOLUME",
    "RIGHT_TOTAL_VOLUME",
    "BILATERAL_HIPPOCAMPUS_VOLUME",
    "HIPPOCAMPUS_ASYMMETRY",
]

CLASSES = ["CN", "MCI", "AD"]


def shape_features(mask, stem):
    """Extract grid-based descriptors, not physical measurements."""

    coords = np.argwhere(mask)
    n = len(coords)
    size = np.array(mask.shape, dtype=float)

    out = {
        stem + "_count": float(n),
        stem + "_fraction": float(n / mask.size),
    }

    names = (
        "surface_ratio",
        "compactness_proxy",
        "components",
        "largest_component_ratio",
        "axis0_center",
        "axis1_center",
        "axis2_center",
        "axis0_extent",
        "axis1_extent",
        "axis2_extent",
        "axis0_spread",
        "axis1_spread",
        "axis2_spread",
        "elongation_proxy",
    )

    if n == 0:
        for name in names:
            out[stem + "_" + name] = 0.0
        return out

    surface = int(
        np.count_nonzero(
            mask & ~ndi.binary_erosion(mask)
        )
    )

    labels, components = ndi.label(mask)

    if components:
        sizes = np.bincount(
            labels[mask].ravel()
        )
        largest = int(sizes[1:].max())
    else:
        largest = 0

    center = coords.mean(axis=0) / size

    extent = (
        coords.max(axis=0)
        - coords.min(axis=0)
        + 1
    ) / size

    spread = coords.std(axis=0) / size

    covariance = (
        np.cov(coords.T)
        if n > 3
        else np.zeros((3, 3))
    )

    eigen = np.maximum(
        np.linalg.eigvalsh(covariance),
        0,
    )

    elongation = float(
        np.sqrt(
            (eigen[-1] + 1)
            / (eigen[0] + 1)
        )
    )

    out.update({
        stem + "_surface_ratio": surface / n,

        stem + "_compactness_proxy": float(
            n ** (2 / 3) / max(surface, 1)
        ),

        stem + "_components": float(components),

        stem + "_largest_component_ratio": (
            largest / n
        ),

        stem + "_elongation_proxy": elongation,
    })

    for axis in range(3):
        out[
            stem + f"_axis{axis}_center"
        ] = float(center[axis])

        out[
            stem + f"_axis{axis}_extent"
        ] = float(extent[axis])

        out[
            stem + f"_axis{axis}_spread"
        ] = float(spread[axis])

    return out


def load_map(ptid, side):

    path = (
        MAPS
        / ptid
        / f"{ptid}_{side}_atlas_aware.npy"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    array = np.load(
        path,
        allow_pickle=False,
    )

    if (
        array.shape != (64, 64, 64)
        or not np.issubdtype(
            array.dtype,
            np.integer,
        )
    ):
        raise ValueError(
            f"Unexpected shape or dtype: "
            f"{path}, {array.shape}, {array.dtype}"
        )

    if not np.isin(
        array,
        (0, 1, 2),
    ).all():
        raise ValueError(
            f"Unexpected label values in {path}"
        )

    return array


def build_data():

    split = pd.read_csv(
        SPLIT,
        dtype={"PTID": str},
    )

    volumes = pd.read_csv(
        VOLUMES,
        dtype={"PTID": str},
    )

    if (
        len(split) != 384
        or split.PTID.nunique() != 384
    ):
        raise ValueError(
            "Frozen 384-patient split has changed."
        )

    expected = {
        "TRAIN": 268,
        "VALIDATION": 58,
        "TEST": 58,
    }

    if split.SPLIT.value_counts().to_dict() != expected:
        raise ValueError(
            "Unexpected frozen split counts."
        )

    if volumes.PTID.duplicated().any():
        raise ValueError(
            "Duplicate PTIDs in volume file."
        )

    dev = split[
        split.SPLIT.isin(
            ["TRAIN", "VALIDATION"]
        )
    ].merge(
        volumes[["PTID"] + ORIGINAL],
        on="PTID",
        how="left",
        validate="one_to_one",
    )

    if (
        len(dev) != 326
        or dev[ORIGINAL].isna().all(axis=1).any()
    ):
        raise ValueError(
            "Incomplete development volume features."
        )

    dev = dev.reset_index(drop=True)

    print(
        "TRAIN:",
        sum(dev.SPLIT == "TRAIN"),
        "VALIDATION:",
        sum(dev.SPLIT == "VALIDATION"),
        flush=True,
    )

    print(
        "TEST arrays are not opened.",
        flush=True,
    )

    print(
        "Labels 1 and 2 have unverified anatomical meanings.",
        flush=True,
    )

    rows = []

    empty = {
        f"{side}_{tag}": 0
        for side in ("left", "right")
        for tag in (
            "union",
            "label1",
            "label2",
        )
    }

    for i, ptid in enumerate(
        dev.PTID,
        start=1,
    ):

        record = {
            "PTID": ptid,
        }

        for side in (
            "left",
            "right",
        ):

            array = load_map(
                ptid,
                side,
            )

            masks = [
                ("union", array > 0),
                ("label1", array == 1),
                ("label2", array == 2),
            ]

            for tag, mask in masks:

                record.update(
                    shape_features(
                        mask,
                        f"{side}_{tag}",
                    )
                )

                if not np.any(mask):
                    empty[f"{side}_{tag}"] += 1

        left = record[
            "left_union_count"
        ]

        right = record[
            "right_union_count"
        ]

        record[
            "left_right_count_asymmetry"
        ] = (
            abs(left - right)
            / max(left + right, 1)
        )

        record[
            "left_right_count_ratio"
        ] = (
            (left + 1)
            / (right + 1)
        )

        for tag in [
            "surface_ratio",
            "compactness_proxy",
            "elongation_proxy",
        ]:

            record[
                "left_right_difference_" + tag
            ] = (
                record["left_union_" + tag]
                - record["right_union_" + tag]
            )

        rows.append(record)

        if i % 50 == 0 or i == len(dev):
            print(
                f"Extracted {i}/{len(dev)}",
                flush=True,
            )

    shapes = pd.DataFrame(rows)

    dev = dev.merge(
        shapes,
        on="PTID",
        validate="one_to_one",
    )

    print(
        "\nEmpty masks / labels:",
        empty,
    )

    print(
        "\nExample nonzero voxel counts:"
    )

    print(
        dev[
            [
                "PTID",
                "left_union_count",
                "right_union_count",
            ]
        ].head().to_string(index=False)
    )

    shape_cols = [
        c
        for c in shapes.columns
        if c != "PTID"
    ]

    return dev, shape_cols


def calculate_metrics(true, predicted):

    return {
        "accuracy": float(
            accuracy_score(
                true,
                predicted,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                true,
                predicted,
            )
        ),

        "macro_f1": float(
            f1_score(
                true,
                predicted,
                average="macro",
                zero_division=0,
            )
        ),
    }


def main():

    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning,
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    data, shape_cols = build_data()

    data.to_csv(
        OUT / "development_shape_features.csv",
        index=False,
    )

    train_mask = (
        data.SPLIT == "TRAIN"
    ).to_numpy()

    val_mask = (
        data.SPLIT == "VALIDATION"
    ).to_numpy()

    y_train = data.loc[
        train_mask,
        "DIAGNOSIS",
    ]

    y_val = data.loc[
        val_mask,
        "DIAGNOSIS",
    ]

    cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42,
    )

    feature_sets = {
        "ORIGINAL_8": ORIGINAL,

        "ATLAS_SHAPES_ONLY": shape_cols,

        "ORIGINAL_8_PLUS_ATLAS_SHAPES": (
            ORIGINAL + shape_cols
        ),
    }

    candidates = {

        "LogisticRegression": (
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
            ),
            {
                "clf__C": [
                    0.01,
                    0.1,
                    1.0,
                ]
            },
        ),

        "RBF_SVM": (
            SVC(
                kernel="rbf",
                class_weight="balanced",
            ),
            {
                "clf__C": [
                    0.1,
                    1.0,
                    10.0,
                ]
            },
        ),

        "ExtraTrees": (
            ExtraTreesClassifier(
                n_estimators=250,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            {
                "clf__min_samples_leaf": [
                    2,
                    5,
                    10,
                ]
            },
        ),
    }

    results = []
    fitted = {}

    print(
        "\nStarting TRAIN-only cross-validation...",
        flush=True,
    )

    for feature_name, cols in feature_sets.items():

        X_train = data.loc[
            train_mask,
            cols,
        ].apply(
            pd.to_numeric,
            errors="coerce",
        )

        X_val = data.loc[
            val_mask,
            cols,
        ].apply(
            pd.to_numeric,
            errors="coerce",
        )

        for model_name, (
            classifier,
            parameters,
        ) in candidates.items():

            print(
                f"\nTraining {feature_name} "
                f"+ {model_name}",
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
                    "variance",
                    VarianceThreshold(
                        threshold=0.0
                    ),
                ),
                (
                    "scale",
                    StandardScaler(),
                ),
                (
                    "clf",
                    clone(classifier),
                ),
            ])

            search = GridSearchCV(
                pipeline,
                parameters,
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

            metrics = calculate_metrics(
                y_val,
                predictions,
            )

            result = {
                "feature_set": feature_name,
                "classifier": model_name,

                "train_cv_macro_f1": float(
                    search.best_score_
                ),

                "validation_accuracy": (
                    metrics["accuracy"]
                ),

                "validation_balanced_accuracy": (
                    metrics["balanced_accuracy"]
                ),

                "validation_macro_f1": (
                    metrics["macro_f1"]
                ),

                "best_params": json.dumps(
                    search.best_params_
                ),
            }

            results.append(result)

            fitted[
                (feature_name, model_name)
            ] = search.best_estimator_

            print(
                result,
                flush=True,
            )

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

    # Candidate selection is based on TRAIN cross-validation.
    best = leaderboard.iloc[0]

    model = fitted[
        (
            best["feature_set"],
            best["classifier"],
        )
    ]

    cols = feature_sets[
        best["feature_set"]
    ]

    X_val = data.loc[
        val_mask,
        cols,
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    predictions = model.predict(
        X_val
    )

    pd.DataFrame({
        "PTID": data.loc[
            val_mask,
            "PTID",
        ].to_numpy(),

        "TRUE": y_val.to_numpy(),

        "PREDICTION": predictions,
    }).to_csv(
        OUT
        / "best_cv_model_validation_predictions.csv",
        index=False,
    )

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=CLASSES,
    )

    pd.DataFrame(
        cm,
        index=[
            f"TRUE_{c}"
            for c in CLASSES
        ],
        columns=[
            f"PRED_{c}"
            for c in CLASSES
        ],
    ).to_csv(
        OUT
        / "best_cv_model_validation_confusion_matrix.csv"
    )

    joblib.dump(
        {
            "model": model,

            "feature_columns": cols,

            "class_names": CLASSES,

            "status": (
                "DEVELOPMENT ONLY - DO NOT DEPLOY"
            ),

            "test_evaluated": False,

            "shape_units": (
                "64x64x64 array grid, not physical mm"
            ),
        },
        OUT
        / "best_train_cv_model_DO_NOT_DEPLOY.joblib",
    )

    print(
        "\n========== FINAL VALIDATION LEADERBOARD =========="
    )

    print(
        leaderboard.to_string(index=False)
    )

    print(
        "\nTRAIN-CV-selected candidate:",
        best["feature_set"],
        "/",
        best["classifier"],
    )

    print(
        "\nFiles saved to:",
        OUT,
    )

    print(
        "\nTEST untouched. Existing NeuroGuard models unchanged."
    )


if __name__ == "__main__":
    main()
