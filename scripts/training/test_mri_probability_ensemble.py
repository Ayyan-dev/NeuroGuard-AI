"""
NeuroGuard AI - Fast MRI Probability Ensemble
==============================================

Combines:
1. Existing 8-feature Gradient Boosting MRI model family
2. Frozen bilateral hippocampus 3D CNN

Protocol
--------
- Clone the existing Gradient Boosting estimator and fit it on TRAIN only.
- Load the already-trained bilateral hippocampus CNN checkpoint.
- Generate VALIDATION probabilities for both models.
- Select the ensemble weight using VALIDATION Macro F1 only.
- Refit the Gradient Boosting clone on TRAIN + VALIDATION.
- Keep the CNN frozen.
- Evaluate the selected ensemble once on TEST.

No existing model file is overwritten.

IMPORTANT
---------
This is an exploratory FYP experiment. The TEST set has already been inspected
in previous MRI experiments, so report any final ensemble result transparently
rather than treating it as a pristine never-seen external benchmark.
"""

from pathlib import Path
import json
import math
import warnings

import joblib
import numpy as np
import pandas as pd
import nibabel as nib

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================

RANDOM_SEED = 42
BATCH_SIZE = 4
NUM_WORKERS = 0
TARGET_SHAPE = (64, 64, 64)

CLASS_ORDER = ["CN", "MCI", "AD"]
LABEL_TO_INDEX = {"CN": 0, "MCI": 1, "AD": 2}
INDEX_TO_LABEL = {v: k for k, v in LABEL_TO_INDEX.items()}

# Saved under scripts/training/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MRI_DIR = PROJECT_ROOT / "data" / "processed" / "mri_classifier"

FEATURES_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)

SPLIT_CSV = MRI_DIR / "mri_classifier_split.csv"
GB_PACKAGE_PATH = MRI_DIR / "best_mri_classifier.joblib"

ROI_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline"
    / "rois"
)

CNN_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bilateral_hippocampus_3dcnn"
)

CNN_CHECKPOINT_PATH = (
    CNN_DIR
    / "best_bilateral_hippocampus_3dcnn.pth"
)

CACHE_DIR = CNN_DIR / "tensor_cache"

OUTPUT_DIR = MRI_DIR / "ensemble_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VALIDATION_WEIGHTS_CSV = OUTPUT_DIR / "validation_weight_search.csv"
TEST_PREDICTIONS_CSV = OUTPUT_DIR / "ensemble_test_predictions.csv"
REPORT_JSON = OUTPUT_DIR / "ensemble_report.json"
SUMMARY_TXT = OUTPUT_DIR / "ensemble_summary.txt"
FINAL_GB_PATH = OUTPUT_DIR / "ensemble_gradient_boosting_train_plus_validation.joblib"
ENSEMBLE_CONFIG_PATH = OUTPUT_DIR / "ensemble_config.json"

# =============================================================================
# REPRODUCIBILITY / DEVICE
# =============================================================================

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def heading(text):
    print()
    print("=" * 105)
    print(text)
    print("=" * 105)


def require(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found:\n{path}")


def normalize_roi(volume):
    volume = np.asarray(volume, dtype=np.float32)
    finite = np.isfinite(volume)

    if not finite.any():
        return np.zeros_like(volume, dtype=np.float32)

    values = volume[finite]
    lower = np.percentile(values, 1)
    upper = np.percentile(values, 99)

    if upper <= lower:
        return np.zeros_like(volume, dtype=np.float32)

    volume = np.clip(volume, lower, upper)
    volume = (volume - lower) / (upper - lower + 1e-8)
    return volume.astype(np.float32)


def center_pad_or_crop(volume, target_shape=TARGET_SHAPE):
    result = volume

    slices = []
    for dimension, target in zip(result.shape, target_shape):
        if dimension > target:
            start = (dimension - target) // 2
            end = start + target
            slices.append(slice(start, end))
        else:
            slices.append(slice(0, dimension))

    result = result[tuple(slices)]

    padding = []
    for dimension, target in zip(result.shape, target_shape):
        difference = target - dimension
        before = difference // 2
        after = difference - before
        padding.append((before, after))

    result = np.pad(
        result,
        padding,
        mode="constant",
        constant_values=0,
    )

    if result.shape != target_shape:
        raise RuntimeError(
            f"Unexpected final ROI shape: {result.shape}"
        )

    return result.astype(np.float32)


def prepare_patient_tensor(ptid):
    patient_dir = ROI_ROOT / str(ptid)
    left_path = patient_dir / f"{ptid}_left_roi.nii.gz"
    right_path = patient_dir / f"{ptid}_right_roi.nii.gz"

    require(left_path)
    require(right_path)

    left = nib.load(str(left_path)).get_fdata(dtype=np.float32)
    right = nib.load(str(right_path)).get_fdata(dtype=np.float32)

    left = center_pad_or_crop(normalize_roi(left))
    right = center_pad_or_crop(normalize_roi(right))

    # Exact preprocessing used during training:
    # RIGHT ROI is mirrored along X into canonical orientation.
    right = np.flip(right, axis=0).copy()

    tensor = np.stack([left, right], axis=0)

    if tensor.shape != (2, 64, 64, 64):
        raise RuntimeError(
            f"Unexpected patient tensor shape for {ptid}: {tensor.shape}"
        )

    return torch.from_numpy(tensor).float()


def get_cached_tensor(ptid):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{ptid}.pt"

    if cache_path.exists():
        return torch.load(
            cache_path,
            map_location="cpu",
            weights_only=True,
        )

    tensor = prepare_patient_tensor(ptid)
    torch.save(tensor, cache_path)
    return tensor


class InferenceDataset(Dataset):
    def __init__(self, dataframe):
        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        ptid = str(row["PTID"])
        diagnosis = str(row["DIAGNOSIS"])

        return {
            "image": get_cached_tensor(ptid).clone(),
            "label": torch.tensor(
                LABEL_TO_INDEX[diagnosis],
                dtype=torch.long,
            ),
            "ptid": ptid,
        }


class BilateralHippocampusCNN(nn.Module):
    """Exact architecture from the user's bilateral hippocampus training file."""

    def __init__(self, number_of_classes=3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),

            nn.Conv3d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),

            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),

            nn.Conv3d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(96),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool3d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(96, 48),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(48, number_of_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def align_sklearn_probabilities(probabilities, classes):
    classes = list(classes)
    aligned = np.zeros((len(probabilities), len(CLASS_ORDER)), dtype=float)

    for output_index, label in enumerate(CLASS_ORDER):
        if label not in classes:
            raise RuntimeError(
                f"Gradient Boosting model missing class {label}. "
                f"classes_={classes}"
            )

        source_index = classes.index(label)
        aligned[:, output_index] = probabilities[:, source_index]

    return aligned


def cnn_probabilities(model, dataframe):
    dataset = InferenceDataset(dataframe)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    model.eval()

    all_probabilities = []
    all_true = []
    all_ptids = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(
                device,
                non_blocking=True,
            )

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            all_probabilities.append(
                probabilities.detach().cpu().numpy()
            )

            all_true.extend(
                batch["label"].detach().cpu().numpy().tolist()
            )

            all_ptids.extend(batch["ptid"])

    return (
        np.concatenate(all_probabilities, axis=0),
        np.asarray(all_true, dtype=int),
        all_ptids,
    )


def metric_dict(y_true_labels, y_pred_labels):
    return {
        "accuracy": float(
            accuracy_score(y_true_labels, y_pred_labels)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true_labels, y_pred_labels)
        ),
        "macro_f1": float(
            f1_score(
                y_true_labels,
                y_pred_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true_labels,
                y_pred_labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true_labels,
            y_pred_labels,
            labels=CLASS_ORDER,
        ).tolist(),
        "classification_report": classification_report(
            y_true_labels,
            y_pred_labels,
            labels=CLASS_ORDER,
            output_dict=True,
            zero_division=0,
        ),
    }


def labels_from_probabilities(probabilities):
    indices = np.argmax(probabilities, axis=1)
    return np.asarray(
        [INDEX_TO_LABEL[int(i)] for i in indices],
        dtype=object,
    )


def print_metrics(name, result):
    print(name)
    print(
        f"  Accuracy:          "
        f"{100 * result['accuracy']:.2f}%"
    )
    print(
        f"  Balanced Accuracy: "
        f"{100 * result['balanced_accuracy']:.2f}%"
    )
    print(
        f"  Macro F1:          "
        f"{100 * result['macro_f1']:.2f}%"
    )
    print(
        f"  Weighted F1:       "
        f"{100 * result['weighted_f1']:.2f}%"
    )
    print("  Confusion matrix [CN, MCI, AD]:")
    for row in result["confusion_matrix"]:
        print("   ", row)


def main():
    heading("NEUROGUARD AI - FAST MRI ENSEMBLE")

    for p in [
        FEATURES_CSV,
        SPLIT_CSV,
        GB_PACKAGE_PATH,
        CNN_CHECKPOINT_PATH,
    ]:
        require(p)

    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # -------------------------------------------------------------------------
    # LOAD FIXED DATA
    # -------------------------------------------------------------------------

    gb_package = joblib.load(GB_PACKAGE_PATH)
    gb_saved_model = gb_package["model"]
    mri_features = list(gb_package["features"])

    features_df = pd.read_csv(FEATURES_CSV)
    split_df = pd.read_csv(SPLIT_CSV)

    merged = split_df[
        ["PTID", "DIAGNOSIS", "SPLIT"]
    ].merge(
        features_df[
            ["PTID"] + mri_features
        ],
        on="PTID",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != 384:
        raise RuntimeError(
            f"Expected 384 patients, found {len(merged)}"
        )

    train_df = merged[merged["SPLIT"] == "TRAIN"].copy()
    val_df = merged[merged["SPLIT"] == "VALIDATION"].copy()
    test_df = merged[merged["SPLIT"] == "TEST"].copy()

    print()
    print("TRAIN:", len(train_df))
    print("VALIDATION:", len(val_df))
    print("TEST:", len(test_df))

    X_train = train_df[mri_features].astype(float)
    y_train = train_df["DIAGNOSIS"].astype(str)

    X_val = val_df[mri_features].astype(float)
    y_val = val_df["DIAGNOSIS"].astype(str).to_numpy()

    X_test = test_df[mri_features].astype(float)
    y_test = test_df["DIAGNOSIS"].astype(str).to_numpy()

    # -------------------------------------------------------------------------
    # LOAD FROZEN CNN
    # -------------------------------------------------------------------------

    heading("LOADING FROZEN BILATERAL HIPPOCAMPUS CNN")

    checkpoint = torch.load(
        CNN_CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    checkpoint_classes = checkpoint.get(
        "class_order",
        CLASS_ORDER,
    )

    if list(checkpoint_classes) != CLASS_ORDER:
        raise RuntimeError(
            "CNN class order is unexpected: "
            f"{checkpoint_classes}"
        )

    cnn_model = BilateralHippocampusCNN(
        number_of_classes=3
    ).to(device)

    cnn_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("Checkpoint:", CNN_CHECKPOINT_PATH)
    print("Best epoch:", checkpoint.get("epoch"))
    print(
        "Saved validation macro F1:",
        checkpoint.get("val_macro_f1"),
    )

    # -------------------------------------------------------------------------
    # DEVELOPMENT GB: clone saved model, fit TRAIN only
    # -------------------------------------------------------------------------

    heading("TRAIN-ONLY GRADIENT BOOSTING FOR ENSEMBLE WEIGHT SELECTION")

    gb_train_only = clone(gb_saved_model)
    gb_train_only.fit(X_train.values, y_train)

    gb_val_prob = align_sklearn_probabilities(
        gb_train_only.predict_proba(X_val.values),
        gb_train_only.classes_,
    )

    gb_val_pred = labels_from_probabilities(gb_val_prob)
    gb_val_metrics = metric_dict(y_val, gb_val_pred)

    print_metrics(
        "Gradient Boosting TRAIN-only -> VALIDATION",
        gb_val_metrics,
    )

    # -------------------------------------------------------------------------
    # CNN VALIDATION
    # -------------------------------------------------------------------------

    heading("CNN VALIDATION PROBABILITIES")

    cnn_val_prob, cnn_val_true_index, cnn_val_ptids = (
        cnn_probabilities(cnn_model, val_df)
    )

    cnn_val_true = np.asarray(
        [INDEX_TO_LABEL[int(i)] for i in cnn_val_true_index],
        dtype=object,
    )

    # Ensure loaders/dataframes are perfectly aligned.
    expected_val_ptids = val_df["PTID"].astype(str).tolist()
    if cnn_val_ptids != expected_val_ptids:
        raise RuntimeError(
            "CNN validation PTID order mismatch."
        )

    if not np.array_equal(cnn_val_true, y_val):
        raise RuntimeError(
            "CNN validation labels do not match split labels."
        )

    cnn_val_pred = labels_from_probabilities(cnn_val_prob)
    cnn_val_metrics = metric_dict(y_val, cnn_val_pred)

    print_metrics("Frozen CNN -> VALIDATION", cnn_val_metrics)

    # -------------------------------------------------------------------------
    # VALIDATION WEIGHT SEARCH
    #
    # ensemble = w * GB + (1-w) * CNN
    # -------------------------------------------------------------------------

    heading("VALIDATION-ONLY ENSEMBLE WEIGHT SEARCH")

    rows = []

    # Fine enough for a fast 2-model ensemble.
    weights = np.round(
        np.arange(0.0, 1.0001, 0.05),
        2,
    )

    for gb_weight in weights:
        cnn_weight = 1.0 - float(gb_weight)

        ensemble_prob = (
            float(gb_weight) * gb_val_prob
            +
            cnn_weight * cnn_val_prob
        )

        pred = labels_from_probabilities(ensemble_prob)
        m = metric_dict(y_val, pred)

        rows.append(
            {
                "gb_weight": float(gb_weight),
                "cnn_weight": float(cnn_weight),
                "validation_accuracy": m["accuracy"],
                "validation_balanced_accuracy": m[
                    "balanced_accuracy"
                ],
                "validation_macro_f1": m["macro_f1"],
                "validation_weighted_f1": m["weighted_f1"],
                "confusion_matrix": m["confusion_matrix"],
            }
        )

    weight_df = pd.DataFrame(rows).sort_values(
        by=[
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "validation_accuracy",
        ],
        ascending=False,
    ).reset_index(drop=True)

    weight_df.to_csv(
        VALIDATION_WEIGHTS_CSV,
        index=False,
    )

    display_df = weight_df.head(10).copy()

    for col in [
        "validation_accuracy",
        "validation_balanced_accuracy",
        "validation_macro_f1",
        "validation_weighted_f1",
    ]:
        display_df[col] = (
            100 * display_df[col]
        ).round(2)

    print(
        display_df[
            [
                "gb_weight",
                "cnn_weight",
                "validation_accuracy",
                "validation_balanced_accuracy",
                "validation_macro_f1",
            ]
        ].to_string(index=False)
    )

    winner = weight_df.iloc[0]
    best_gb_weight = float(winner["gb_weight"])
    best_cnn_weight = float(winner["cnn_weight"])

    heading("SELECTED ENSEMBLE")

    print(
        f"Gradient Boosting weight: "
        f"{best_gb_weight:.2f}"
    )
    print(
        f"CNN weight:               "
        f"{best_cnn_weight:.2f}"
    )
    print(
        f"Validation Accuracy:       "
        f"{100 * winner['validation_accuracy']:.2f}%"
    )
    print(
        f"Validation Balanced Acc:   "
        f"{100 * winner['validation_balanced_accuracy']:.2f}%"
    )
    print(
        f"Validation Macro F1:       "
        f"{100 * winner['validation_macro_f1']:.2f}%"
    )

    # -------------------------------------------------------------------------
    # FINAL GB: TRAIN + VALIDATION
    # -------------------------------------------------------------------------

    heading("REFITTING GRADIENT BOOSTING ON TRAIN + VALIDATION")

    train_val_df = pd.concat(
        [train_df, val_df],
        ignore_index=True,
    )

    X_train_val = train_val_df[mri_features].astype(float)
    y_train_val = train_val_df["DIAGNOSIS"].astype(str)

    gb_final = clone(gb_saved_model)
    gb_final.fit(
        X_train_val.values,
        y_train_val,
    )

    joblib.dump(
        {
            "model": gb_final,
            "features": mri_features,
            "model_name": "Gradient Boosting - ensemble component",
            "training_rows": int(len(train_val_df)),
        },
        FINAL_GB_PATH,
    )

    print("Saved final GB component:")
    print(FINAL_GB_PATH)

    # -------------------------------------------------------------------------
    # FINAL TEST
    # -------------------------------------------------------------------------

    heading("FINAL TEST EVALUATION")

    gb_test_prob = align_sklearn_probabilities(
        gb_final.predict_proba(X_test.values),
        gb_final.classes_,
    )

    gb_test_pred = labels_from_probabilities(gb_test_prob)
    gb_test_metrics = metric_dict(y_test, gb_test_pred)

    cnn_test_prob, cnn_test_true_index, cnn_test_ptids = (
        cnn_probabilities(cnn_model, test_df)
    )

    expected_test_ptids = test_df["PTID"].astype(str).tolist()

    if cnn_test_ptids != expected_test_ptids:
        raise RuntimeError(
            "CNN test PTID order mismatch."
        )

    cnn_test_true = np.asarray(
        [INDEX_TO_LABEL[int(i)] for i in cnn_test_true_index],
        dtype=object,
    )

    if not np.array_equal(cnn_test_true, y_test):
        raise RuntimeError(
            "CNN test labels do not match split labels."
        )

    cnn_test_pred = labels_from_probabilities(cnn_test_prob)
    cnn_test_metrics = metric_dict(
        y_test,
        cnn_test_pred,
    )

    ensemble_test_prob = (
        best_gb_weight * gb_test_prob
        +
        best_cnn_weight * cnn_test_prob
    )

    ensemble_test_pred = labels_from_probabilities(
        ensemble_test_prob
    )

    ensemble_test_metrics = metric_dict(
        y_test,
        ensemble_test_pred,
    )

    print_metrics(
        "Gradient Boosting component - TEST",
        gb_test_metrics,
    )
    print()
    print_metrics(
        "Frozen bilateral CNN - TEST",
        cnn_test_metrics,
    )
    print()
    print_metrics(
        "Selected probability ensemble - TEST",
        ensemble_test_metrics,
    )

    # -------------------------------------------------------------------------
    # SAVE PER-PATIENT TEST PREDICTIONS
    # -------------------------------------------------------------------------

    pred_df = pd.DataFrame(
        {
            "PTID": expected_test_ptids,
            "TRUE_DIAGNOSIS": y_test,
            "GB_PREDICTION": gb_test_pred,
            "CNN_PREDICTION": cnn_test_pred,
            "ENSEMBLE_PREDICTION": ensemble_test_pred,
            "ENSEMBLE_CORRECT": (
                ensemble_test_pred == y_test
            ),
        }
    )

    for i, label in enumerate(CLASS_ORDER):
        pred_df[f"GB_PROB_{label}"] = gb_test_prob[:, i]
        pred_df[f"CNN_PROB_{label}"] = cnn_test_prob[:, i]
        pred_df[f"ENSEMBLE_PROB_{label}"] = ensemble_test_prob[:, i]

    pred_df.to_csv(
        TEST_PREDICTIONS_CSV,
        index=False,
    )

    # -------------------------------------------------------------------------
    # SAVE CONFIG / REPORT
    # -------------------------------------------------------------------------

    ensemble_config = {
        "class_order": CLASS_ORDER,
        "gradient_boosting_weight": best_gb_weight,
        "bilateral_cnn_weight": best_cnn_weight,
        "gradient_boosting_model": str(FINAL_GB_PATH),
        "bilateral_cnn_checkpoint": str(CNN_CHECKPOINT_PATH),
        "selection_metric": "validation_macro_f1",
        "validation_accuracy": float(
            winner["validation_accuracy"]
        ),
        "validation_balanced_accuracy": float(
            winner["validation_balanced_accuracy"]
        ),
        "validation_macro_f1": float(
            winner["validation_macro_f1"]
        ),
    }

    ENSEMBLE_CONFIG_PATH.write_text(
        json.dumps(
            ensemble_config,
            indent=2,
        ),
        encoding="utf-8",
    )

    report = {
        "protocol": (
            "Ensemble weight selected on VALIDATION using a TRAIN-only "
            "clone of the existing Gradient Boosting model and the frozen "
            "bilateral hippocampus CNN. Gradient Boosting was then refit on "
            "TRAIN+VALIDATION. CNN checkpoint remained frozen. Selected "
            "ensemble evaluated on TEST."
        ),
        "warning": (
            "The TEST set had already been inspected in previous MRI "
            "experiments, so this result should be described transparently "
            "as an exploratory held-out evaluation rather than a pristine "
            "never-inspected external benchmark."
        ),
        "weights": {
            "gradient_boosting": best_gb_weight,
            "bilateral_cnn": best_cnn_weight,
        },
        "validation": {
            "gb_train_only": gb_val_metrics,
            "cnn_frozen": cnn_val_metrics,
            "ensemble_selected": {
                "accuracy": float(
                    winner["validation_accuracy"]
                ),
                "balanced_accuracy": float(
                    winner["validation_balanced_accuracy"]
                ),
                "macro_f1": float(
                    winner["validation_macro_f1"]
                ),
            },
        },
        "test": {
            "gradient_boosting": gb_test_metrics,
            "bilateral_cnn": cnn_test_metrics,
            "ensemble": ensemble_test_metrics,
        },
        "files": {
            "gradient_boosting_component": str(FINAL_GB_PATH),
            "cnn_checkpoint": str(CNN_CHECKPOINT_PATH),
            "ensemble_config": str(ENSEMBLE_CONFIG_PATH),
            "test_predictions": str(TEST_PREDICTIONS_CSV),
        },
    }

    REPORT_JSON.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = f"""
NEUROGUARD MRI ENSEMBLE RESULT
==============================

Selected using VALIDATION only:
  Gradient Boosting weight: {best_gb_weight:.2f}
  Bilateral CNN weight:     {best_cnn_weight:.2f}

VALIDATION ensemble:
  Accuracy:          {100 * winner['validation_accuracy']:.2f}%
  Balanced Accuracy: {100 * winner['validation_balanced_accuracy']:.2f}%
  Macro F1:          {100 * winner['validation_macro_f1']:.2f}%

TEST Gradient Boosting:
  Accuracy:          {100 * gb_test_metrics['accuracy']:.2f}%
  Balanced Accuracy: {100 * gb_test_metrics['balanced_accuracy']:.2f}%
  Macro F1:          {100 * gb_test_metrics['macro_f1']:.2f}%

TEST Bilateral CNN:
  Accuracy:          {100 * cnn_test_metrics['accuracy']:.2f}%
  Balanced Accuracy: {100 * cnn_test_metrics['balanced_accuracy']:.2f}%
  Macro F1:          {100 * cnn_test_metrics['macro_f1']:.2f}%

TEST ENSEMBLE:
  Accuracy:          {100 * ensemble_test_metrics['accuracy']:.2f}%
  Balanced Accuracy: {100 * ensemble_test_metrics['balanced_accuracy']:.2f}%
  Macro F1:          {100 * ensemble_test_metrics['macro_f1']:.2f}%

Ensemble config:
  {ENSEMBLE_CONFIG_PATH}

Test predictions:
  {TEST_PREDICTIONS_CSV}

IMPORTANT:
  Existing best_mri_classifier.joblib was NOT overwritten.
  Do not integrate the ensemble into NeuroGuard until this result is reviewed.
""".strip()

    SUMMARY_TXT.write_text(
        summary,
        encoding="utf-8",
    )

    heading("COMPLETE")
    print(summary)


if __name__ == "__main__":
    main()
