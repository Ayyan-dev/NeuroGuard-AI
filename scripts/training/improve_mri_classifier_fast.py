"""
NeuroGuard AI - Fast MRI Classifier Improvement
================================================

Goal
----
Improve the existing 8-feature hippocampal MRI classifier without changing
MRI preprocessing, segmentation, feature extraction, the clinical model, or
the frozen patient split.

Scientific protocol
-------------------
1. Hyperparameters are tuned ONLY inside TRAIN using 5-fold stratified CV.
2. One best model from each model family is evaluated on VALIDATION.
3. The family winner is selected using VALIDATION Macro F1, then Balanced Accuracy.
4. Only after selection, the winner is refit on TRAIN + VALIDATION.
5. TEST is evaluated exactly once for the selected candidate.
6. The existing best_mri_classifier.joblib is NEVER overwritten by this script.

The resulting candidate remains compatible with NeuroGuard because it accepts
the exact same 8 MRI features and exposes predict() + predict_proba().
"""

from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.utils.class_weight import compute_sample_weight


warnings.filterwarnings("ignore")

RANDOM_SEED = 42
CLASS_ORDER = ["CN", "MCI", "AD"]

# This file should be saved under scripts/training/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MRI_DIR = PROJECT_ROOT / "data" / "processed" / "mri_classifier"
FEATURES_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "full_adni_hippocampus_pipeline"
    / "hippocampus_features.csv"
)
SPLIT_PATH = MRI_DIR / "mri_classifier_split.csv"
OLD_MODEL_PATH = MRI_DIR / "best_mri_classifier.joblib"

OUTPUT_DIR = MRI_DIR / "accuracy_improvement"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_PATH = OUTPUT_DIR / "best_mri_classifier_candidate.joblib"
RESULTS_CSV = OUTPUT_DIR / "model_family_validation_results.csv"
REPORT_JSON = OUTPUT_DIR / "mri_accuracy_improvement_report.json"
REPORT_TXT = OUTPUT_DIR / "mri_accuracy_improvement_summary.txt"


def heading(text):
    print()
    print("=" * 100)
    print(text)
    print("=" * 100)


def metric_dict(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=CLASS_ORDER
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=CLASS_ORDER,
            output_dict=True,
            zero_division=0,
        ),
    }


def print_metrics(name, metrics):
    print(f"{name}")
    print(f"  Accuracy:          {metrics['accuracy'] * 100:.2f}%")
    print(f"  Balanced Accuracy: {metrics['balanced_accuracy'] * 100:.2f}%")
    print(f"  Macro F1:          {metrics['macro_f1'] * 100:.2f}%")
    print(f"  Weighted F1:       {metrics['weighted_f1'] * 100:.2f}%")
    print("  Confusion matrix [CN, MCI, AD]:")
    for row in metrics["confusion_matrix"]:
        print("   ", row)


def validate_files():
    missing = []
    for p in [FEATURES_PATH, SPLIT_PATH, OLD_MODEL_PATH]:
        if not p.exists():
            missing.append(str(p))
    if missing:
        raise FileNotFoundError(
            "Required file(s) missing:\n" + "\n".join(missing)
        )


def make_scaled_svc():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                SVC(
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def make_logistic():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def make_poly_logistic():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def make_rf():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=500,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def make_extra_trees():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=500,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def make_gradient_boosting():
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                GradientBoostingClassifier(
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def fit_grid(
    family_name,
    estimator,
    param_grid,
    X_train,
    y_train,
    cv,
    use_sample_weight=False,
):
    print()
    print(f"Tuning {family_name} ...")
    start = time.time()

    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0,
        error_score="raise",
    )

    fit_kwargs = {}
    if use_sample_weight:
        weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train,
        )
        fit_kwargs["model__sample_weight"] = weights

    search.fit(X_train, y_train, **fit_kwargs)

    elapsed = time.time() - start

    print(f"  Best TRAIN-CV Macro F1: {search.best_score_ * 100:.2f}%")
    print(f"  Best params: {search.best_params_}")
    print(f"  Time: {elapsed:.1f} sec")

    return search.best_estimator_, search.best_params_, float(search.best_score_), elapsed


def main():
    heading("NEUROGUARD AI - FAST MRI ACCURACY IMPROVEMENT")

    validate_files()

    old_package = joblib.load(OLD_MODEL_PATH)
    old_model = old_package["model"]
    features = list(old_package["features"])

    print("Existing MRI model:", old_package.get("model_name", type(old_model).__name__))
    print("Feature count:", len(features))
    print("Features:")
    for f in features:
        print("  -", f)

    feature_df = pd.read_csv(FEATURES_PATH)
    split_df = pd.read_csv(SPLIT_PATH)

    required_split = {"PTID", "DIAGNOSIS", "SPLIT"}
    if not required_split.issubset(split_df.columns):
        raise RuntimeError(
            f"Split file must contain {sorted(required_split)}. "
            f"Found: {list(split_df.columns)}"
        )

    required_features = {"PTID", *features}
    if not required_features.issubset(feature_df.columns):
        missing = sorted(required_features - set(feature_df.columns))
        raise RuntimeError(
            "MRI feature file is missing columns:\n" + "\n".join(missing)
        )

    aligned = split_df[
        ["PTID", "DIAGNOSIS", "SPLIT"]
    ].merge(
        feature_df[["PTID"] + features],
        on="PTID",
        how="inner",
        validate="one_to_one",
    )

    for f in features:
        aligned[f] = pd.to_numeric(aligned[f], errors="coerce")

    print()
    print("Aligned patients:", len(aligned))
    print("Unique patients:", aligned["PTID"].nunique())
    print("Missing feature values:", int(aligned[features].isna().sum().sum()))

    train = aligned[aligned["SPLIT"] == "TRAIN"].copy()
    val = aligned[aligned["SPLIT"] == "VALIDATION"].copy()
    test = aligned[aligned["SPLIT"] == "TEST"].copy()

    if min(len(train), len(val), len(test)) == 0:
        raise RuntimeError(
            f"Split sizes invalid: TRAIN={len(train)}, "
            f"VALIDATION={len(val)}, TEST={len(test)}"
        )

    print()
    print(f"TRAIN:      {len(train)}")
    print(f"VALIDATION: {len(val)}")
    print(f"TEST:       {len(test)}")
    print()
    print("TRAIN class counts:")
    print(train["DIAGNOSIS"].value_counts().to_string())
    print()
    print("VALIDATION class counts:")
    print(val["DIAGNOSIS"].value_counts().to_string())
    print()
    print("TEST class counts:")
    print(test["DIAGNOSIS"].value_counts().to_string())

    X_train = train[features].astype(float)
    y_train = train["DIAGNOSIS"].astype(str)

    X_val = val[features].astype(float)
    y_val = val["DIAGNOSIS"].astype(str)

    X_test = test[features].astype(float)
    y_test = test["DIAGNOSIS"].astype(str)

    heading("EXISTING MODEL REFERENCE")

    old_val_pred = old_model.predict(X_val.values)
    old_val_metrics = metric_dict(y_val, old_val_pred)
    print_metrics("Existing model - VALIDATION", old_val_metrics)

    old_test_pred = old_model.predict(X_test.values)
    old_test_metrics = metric_dict(y_test, old_test_pred)
    print()
    print_metrics("Existing model - TEST (reference only)", old_test_metrics)

    heading("TUNING CANDIDATES USING TRAIN ONLY")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    candidate_specs = [
        (
            "RBF_SVM",
            make_scaled_svc(),
            {
                "model__C": [0.1, 0.3, 1, 3, 10, 30],
                "model__gamma": ["scale", 0.01, 0.03, 0.1, 0.3, 1.0],
            },
            False,
        ),
        (
            "ExtraTrees",
            make_extra_trees(),
            {
                "model__max_depth": [None, 5, 8, 12],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.75, 1.0],
            },
            False,
        ),
        (
            "RandomForest",
            make_rf(),
            {
                "model__max_depth": [None, 5, 8, 12],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.75, 1.0],
            },
            False,
        ),
        (
            "GradientBoosting",
            make_gradient_boosting(),
            {
                "model__n_estimators": [50, 100, 200],
                "model__learning_rate": [0.02, 0.05, 0.1],
                "model__max_depth": [1, 2, 3],
                "model__subsample": [0.7, 1.0],
            },
            True,
        ),
        (
            "LogisticRegression",
            make_logistic(),
            {
                "model__C": [0.03, 0.1, 0.3, 1, 3, 10, 30],
            },
            False,
        ),
        (
            "PolynomialLogistic",
            make_poly_logistic(),
            {
                "model__C": [0.01, 0.03, 0.1, 0.3, 1, 3],
            },
            False,
        ),
    ]

    family_results = []
    family_models = {}

    for family_name, estimator, grid, use_weights in candidate_specs:
        best_model, best_params, cv_macro_f1, elapsed = fit_grid(
            family_name=family_name,
            estimator=estimator,
            param_grid=grid,
            X_train=X_train,
            y_train=y_train,
            cv=cv,
            use_sample_weight=use_weights,
        )

        val_pred = best_model.predict(X_val)
        val_metrics = metric_dict(y_val, val_pred)

        print_metrics(f"  {family_name} - VALIDATION", val_metrics)

        family_models[family_name] = {
            "model": best_model,
            "use_sample_weight": use_weights,
        }

        family_results.append(
            {
                "family": family_name,
                "cv_macro_f1": cv_macro_f1,
                "validation_accuracy": val_metrics["accuracy"],
                "validation_balanced_accuracy": val_metrics["balanced_accuracy"],
                "validation_macro_f1": val_metrics["macro_f1"],
                "validation_weighted_f1": val_metrics["weighted_f1"],
                "best_params": best_params,
                "tuning_seconds": elapsed,
                "validation_confusion_matrix": val_metrics["confusion_matrix"],
            }
        )

    results_df = pd.DataFrame(family_results)
    results_df = results_df.sort_values(
        by=[
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "validation_accuracy",
        ],
        ascending=False,
    ).reset_index(drop=True)

    results_df.to_csv(RESULTS_CSV, index=False)

    heading("VALIDATION LEADERBOARD")

    display_cols = [
        "family",
        "cv_macro_f1",
        "validation_accuracy",
        "validation_balanced_accuracy",
        "validation_macro_f1",
    ]
    display_df = results_df[display_cols].copy()
    for c in display_cols[1:]:
        display_df[c] = (display_df[c] * 100).round(2)

    print(display_df.to_string(index=False))

    winner_name = str(results_df.iloc[0]["family"])
    winner_train_model = family_models[winner_name]["model"]
    winner_use_weights = family_models[winner_name]["use_sample_weight"]

    heading("SELECTED MODEL")
    print("Winner selected from VALIDATION only:", winner_name)
    print(
        "Validation Macro F1:",
        f"{results_df.iloc[0]['validation_macro_f1'] * 100:.2f}%"
    )
    print(
        "Validation Balanced Accuracy:",
        f"{results_df.iloc[0]['validation_balanced_accuracy'] * 100:.2f}%"
    )
    print(
        "Validation Accuracy:",
        f"{results_df.iloc[0]['validation_accuracy'] * 100:.2f}%"
    )

    # Refit selected configuration on TRAIN + VALIDATION.
    train_val = pd.concat([train, val], ignore_index=True)
    X_train_val = train_val[features].astype(float)
    y_train_val = train_val["DIAGNOSIS"].astype(str)

    final_candidate = clone(winner_train_model)

    fit_kwargs = {}
    if winner_use_weights:
        weights_train_val = compute_sample_weight(
            class_weight="balanced",
            y=y_train_val,
        )
        fit_kwargs["model__sample_weight"] = weights_train_val

    final_candidate.fit(X_train_val, y_train_val, **fit_kwargs)

    heading("FINAL UNTOUCHED TEST EVALUATION")

    candidate_test_pred = final_candidate.predict(X_test)
    candidate_test_metrics = metric_dict(y_test, candidate_test_pred)

    print_metrics("Selected candidate - TEST", candidate_test_metrics)

    print()
    print("Comparison with existing MRI model:")
    print(
        f"  Existing TEST accuracy:  {old_test_metrics['accuracy'] * 100:.2f}%"
    )
    print(
        f"  Candidate TEST accuracy: {candidate_test_metrics['accuracy'] * 100:.2f}%"
    )
    print(
        f"  Difference:              "
        f"{(candidate_test_metrics['accuracy'] - old_test_metrics['accuracy']) * 100:+.2f} points"
    )
    print()
    print(
        f"  Existing TEST Macro F1:  {old_test_metrics['macro_f1'] * 100:.2f}%"
    )
    print(
        f"  Candidate TEST Macro F1: {candidate_test_metrics['macro_f1'] * 100:.2f}%"
    )
    print(
        f"  Difference:              "
        f"{(candidate_test_metrics['macro_f1'] - old_test_metrics['macro_f1']) * 100:+.2f} points"
    )

    candidate_package = {
        "model": final_candidate,
        "features": features,
        "model_name": winner_name,
        "class_order": CLASS_ORDER,
        "random_seed": RANDOM_SEED,
        "selection_protocol": (
            "Hyperparameters tuned by 5-fold CV on TRAIN only; "
            "model family selected by VALIDATION Macro F1 then Balanced Accuracy; "
            "winner refit on TRAIN+VALIDATION; TEST evaluated once."
        ),
        "train_patient_count": int(len(train)),
        "validation_patient_count": int(len(val)),
        "test_patient_count": int(len(test)),
        "test_metrics": {
            "accuracy": candidate_test_metrics["accuracy"],
            "balanced_accuracy": candidate_test_metrics["balanced_accuracy"],
            "macro_f1": candidate_test_metrics["macro_f1"],
            "weighted_f1": candidate_test_metrics["weighted_f1"],
            "confusion_matrix": candidate_test_metrics["confusion_matrix"],
        },
    }

    joblib.dump(candidate_package, CANDIDATE_PATH)

    report = {
        "protocol": candidate_package["selection_protocol"],
        "features": features,
        "split_sizes": {
            "train": int(len(train)),
            "validation": int(len(val)),
            "test": int(len(test)),
        },
        "existing_model": {
            "name": old_package.get("model_name", type(old_model).__name__),
            "validation": old_val_metrics,
            "test": old_test_metrics,
        },
        "validation_leaderboard": family_results,
        "selected_candidate": {
            "name": winner_name,
            "validation": {
                "accuracy": float(results_df.iloc[0]["validation_accuracy"]),
                "balanced_accuracy": float(
                    results_df.iloc[0]["validation_balanced_accuracy"]
                ),
                "macro_f1": float(results_df.iloc[0]["validation_macro_f1"]),
            },
            "test": candidate_test_metrics,
            "saved_model": str(CANDIDATE_PATH),
        },
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    summary = f"""
NEUROGUARD MRI ACCURACY IMPROVEMENT
====================================

Selected candidate: {winner_name}

Existing TEST:
  Accuracy:          {old_test_metrics['accuracy'] * 100:.2f}%
  Balanced Accuracy: {old_test_metrics['balanced_accuracy'] * 100:.2f}%
  Macro F1:          {old_test_metrics['macro_f1'] * 100:.2f}%

Candidate TEST:
  Accuracy:          {candidate_test_metrics['accuracy'] * 100:.2f}%
  Balanced Accuracy: {candidate_test_metrics['balanced_accuracy'] * 100:.2f}%
  Macro F1:          {candidate_test_metrics['macro_f1'] * 100:.2f}%

Accuracy difference:
  {(candidate_test_metrics['accuracy'] - old_test_metrics['accuracy']) * 100:+.2f} percentage points

Macro F1 difference:
  {(candidate_test_metrics['macro_f1'] - old_test_metrics['macro_f1']) * 100:+.2f} percentage points

Candidate model:
  {CANDIDATE_PATH}

IMPORTANT:
  The existing best_mri_classifier.joblib was NOT overwritten.
""".strip()

    REPORT_TXT.write_text(summary, encoding="utf-8")

    heading("COMPLETE")
    print(summary)
    print()
    print("Validation leaderboard:", RESULTS_CSV)
    print("Detailed report:", REPORT_JSON)
    print()
    print("DO NOT replace best_mri_classifier.joblib yet.")
    print("Send the COMPLETE section above to ChatGPT first.")


if __name__ == "__main__":
    main()
