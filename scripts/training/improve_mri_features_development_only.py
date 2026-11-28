"""
NeuroGuard AI - MRI Feature Engineering Experiment (Development Only)
====================================================================

Purpose
-------
Try to improve the MRI classifier using the same frozen 8 hippocampal
measurements, but with additional non-destructive derived features such as
left/right ratios and anterior/posterior proportions.

IMPORTANT SCIENTIFIC RULE
-------------------------
THIS SCRIPT DOES NOT READ OR EVALUATE THE TEST SET.

It uses:
    TRAIN -> repeated stratified cross-validation for model/feature tuning
    VALIDATION -> one development comparison after CV selection

Only if the validation result looks genuinely better should a separate final
script refit on TRAIN + VALIDATION and evaluate TEST once.

The current best_mri_classifier.joblib is never overwritten.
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
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import (
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
CLASS_ORDER = ["CN", "MCI", "AD"]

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

OUTPUT_DIR = MRI_DIR / "feature_engineering_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_CSV = OUTPUT_DIR / "development_leaderboard.csv"
BEST_DEV_MODEL_PATH = OUTPUT_DIR / "best_development_candidate.joblib"
REPORT_JSON = OUTPUT_DIR / "development_report.json"
REPORT_TXT = OUTPUT_DIR / "development_summary.txt"


def heading(text):
    print()
    print("=" * 105)
    print(text)
    print("=" * 105)


def safe_div(a, b, eps=1e-8):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return a / np.where(np.abs(b) < eps, eps, b)


def engineer_features(df):
    """
    Build clinically interpretable derived hippocampal features from the
    same eight frozen measurements. No external data is introduced.
    """
    x = df.copy()

    la = x["LEFT_ANTERIOR_VOLUME"].astype(float)
    lp = x["LEFT_POSTERIOR_VOLUME"].astype(float)
    lt = x["LEFT_TOTAL_VOLUME"].astype(float)

    ra = x["RIGHT_ANTERIOR_VOLUME"].astype(float)
    rp = x["RIGHT_POSTERIOR_VOLUME"].astype(float)
    rt = x["RIGHT_TOTAL_VOLUME"].astype(float)

    bilateral = x["BILATERAL_HIPPOCAMPUS_VOLUME"].astype(float)
    asym = x["HIPPOCAMPUS_ASYMMETRY"].astype(float)

    bilateral_ant = la + ra
    bilateral_post = lp + rp

    derived = pd.DataFrame(index=x.index)

    # Side-to-side relationships
    derived["LEFT_RIGHT_TOTAL_RATIO"] = safe_div(lt, rt)
    derived["RIGHT_LEFT_TOTAL_RATIO"] = safe_div(rt, lt)
    derived["LEFT_RIGHT_ANTERIOR_RATIO"] = safe_div(la, ra)
    derived["LEFT_RIGHT_POSTERIOR_RATIO"] = safe_div(lp, rp)

    # Within-side composition
    derived["LEFT_ANTERIOR_PROPORTION"] = safe_div(la, lt)
    derived["LEFT_POSTERIOR_PROPORTION"] = safe_div(lp, lt)
    derived["RIGHT_ANTERIOR_PROPORTION"] = safe_div(ra, rt)
    derived["RIGHT_POSTERIOR_PROPORTION"] = safe_div(rp, rt)

    # Bilateral composition
    derived["BILATERAL_ANTERIOR_VOLUME"] = bilateral_ant
    derived["BILATERAL_POSTERIOR_VOLUME"] = bilateral_post
    derived["ANTERIOR_POSTERIOR_RATIO"] = safe_div(
        bilateral_ant, bilateral_post
    )
    derived["ANTERIOR_SHARE_OF_BILATERAL"] = safe_div(
        bilateral_ant, bilateral
    )
    derived["POSTERIOR_SHARE_OF_BILATERAL"] = safe_div(
        bilateral_post, bilateral
    )

    # Absolute / normalized left-right differences
    derived["ABS_TOTAL_LR_DIFFERENCE"] = np.abs(lt - rt)
    derived["NORMALIZED_TOTAL_LR_DIFFERENCE"] = safe_div(
        np.abs(lt - rt), bilateral
    )
    derived["ABS_ANTERIOR_LR_DIFFERENCE"] = np.abs(la - ra)
    derived["ABS_POSTERIOR_LR_DIFFERENCE"] = np.abs(lp - rp)

    # Existing asymmetry represented in a robust absolute form too
    derived["ABS_HIPPOCAMPUS_ASYMMETRY"] = np.abs(asym)

    # Simple summaries
    derived["MEAN_SIDE_TOTAL_VOLUME"] = (lt + rt) / 2.0
    derived["ANTERIOR_MINUS_POSTERIOR"] = bilateral_ant - bilateral_post

    return derived.replace([np.inf, -np.inf], np.nan)


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro")
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted")
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=CLASS_ORDER,
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=CLASS_ORDER,
            output_dict=True,
            zero_division=0,
        ),
    }


def print_metrics(name, m):
    print(name)
    print(f"  Accuracy:          {m['accuracy'] * 100:.2f}%")
    print(f"  Balanced Accuracy: {m['balanced_accuracy'] * 100:.2f}%")
    print(f"  Macro F1:          {m['macro_f1'] * 100:.2f}%")
    print(f"  Weighted F1:       {m['weighted_f1'] * 100:.2f}%")
    print("  Confusion matrix [CN, MCI, AD]:")
    for row in m["confusion_matrix"]:
        print("   ", row)


def validate_files():
    missing = []
    for path in [FEATURES_PATH, SPLIT_PATH, OLD_MODEL_PATH]:
        if not path.exists():
            missing.append(str(path))
    if missing:
        raise FileNotFoundError(
            "Missing required files:\n" + "\n".join(missing)
        )


def main():
    heading("NEUROGUARD AI - MRI FEATURE ENGINEERING EXPERIMENT")

    validate_files()

    old_package = joblib.load(OLD_MODEL_PATH)
    original_features = list(old_package["features"])

    feature_df = pd.read_csv(FEATURES_PATH)
    split_df = pd.read_csv(SPLIT_PATH)

    required_split = {"PTID", "DIAGNOSIS", "SPLIT"}
    if not required_split.issubset(split_df.columns):
        raise RuntimeError(
            f"Split file must contain {sorted(required_split)}"
        )

    needed = {"PTID", *original_features}
    if not needed.issubset(feature_df.columns):
        missing = sorted(needed - set(feature_df.columns))
        raise RuntimeError(
            "Feature file missing:\n" + "\n".join(missing)
        )

    aligned = split_df[
        ["PTID", "DIAGNOSIS", "SPLIT"]
    ].merge(
        feature_df[["PTID"] + original_features],
        on="PTID",
        how="inner",
        validate="one_to_one",
    )

    # Deliberately exclude TEST from all development work.
    dev = aligned[
        aligned["SPLIT"].isin(["TRAIN", "VALIDATION"])
    ].copy()

    train = dev[dev["SPLIT"] == "TRAIN"].copy()
    val = dev[dev["SPLIT"] == "VALIDATION"].copy()

    print("Patients used in this script:")
    print("  TRAIN:", len(train))
    print("  VALIDATION:", len(val))
    print("  TEST: NOT LOADED FOR MODEL DEVELOPMENT")
    print()

    print("TRAIN counts:")
    print(train["DIAGNOSIS"].value_counts().to_string())
    print()
    print("VALIDATION counts:")
    print(val["DIAGNOSIS"].value_counts().to_string())

    train_original = train[original_features].astype(float)
    val_original = val[original_features].astype(float)

    train_derived = engineer_features(train_original)
    val_derived = engineer_features(val_original)

    # Feature sets. We explicitly test redundancy reduction as well as
    # original + engineered information.
    feature_sets = {}

    feature_sets["ORIGINAL_8"] = (
        train_original.copy(),
        val_original.copy(),
    )

    component_features = [
        "LEFT_ANTERIOR_VOLUME",
        "LEFT_POSTERIOR_VOLUME",
        "RIGHT_ANTERIOR_VOLUME",
        "RIGHT_POSTERIOR_VOLUME",
        "HIPPOCAMPUS_ASYMMETRY",
    ]
    feature_sets["COMPONENTS_5"] = (
        train_original[component_features].copy(),
        val_original[component_features].copy(),
    )

    compact_features = [
        "LEFT_TOTAL_VOLUME",
        "RIGHT_TOTAL_VOLUME",
        "HIPPOCAMPUS_ASYMMETRY",
    ]
    feature_sets["COMPACT_TOTALS_3"] = (
        train_original[compact_features].copy(),
        val_original[compact_features].copy(),
    )

    engineered_all_train = pd.concat(
        [
            train_original.reset_index(drop=True),
            train_derived.reset_index(drop=True),
        ],
        axis=1,
    )
    engineered_all_val = pd.concat(
        [
            val_original.reset_index(drop=True),
            val_derived.reset_index(drop=True),
        ],
        axis=1,
    )
    feature_sets["ORIGINAL_PLUS_DERIVED"] = (
        engineered_all_train,
        engineered_all_val,
    )

    compact_plus_derived_train = pd.concat(
        [
            train_original[
                [
                    "LEFT_ANTERIOR_VOLUME",
                    "LEFT_POSTERIOR_VOLUME",
                    "RIGHT_ANTERIOR_VOLUME",
                    "RIGHT_POSTERIOR_VOLUME",
                    "BILATERAL_HIPPOCAMPUS_VOLUME",
                    "HIPPOCAMPUS_ASYMMETRY",
                ]
            ].reset_index(drop=True),
            train_derived.reset_index(drop=True),
        ],
        axis=1,
    )

    compact_plus_derived_val = pd.concat(
        [
            val_original[
                [
                    "LEFT_ANTERIOR_VOLUME",
                    "LEFT_POSTERIOR_VOLUME",
                    "RIGHT_ANTERIOR_VOLUME",
                    "RIGHT_POSTERIOR_VOLUME",
                    "BILATERAL_HIPPOCAMPUS_VOLUME",
                    "HIPPOCAMPUS_ASYMMETRY",
                ]
            ].reset_index(drop=True),
            val_derived.reset_index(drop=True),
        ],
        axis=1,
    )

    feature_sets["REDUCED_PLUS_DERIVED"] = (
        compact_plus_derived_train,
        compact_plus_derived_val,
    )

    y_train = train["DIAGNOSIS"].astype(str).reset_index(drop=True)
    y_val = val["DIAGNOSIS"].astype(str).reset_index(drop=True)

    cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=3,
        random_state=RANDOM_SEED,
    )

    model_specs = {
        "RBF_SVM": (
            Pipeline(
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
            ),
            {
                "model__C": [0.1, 0.3, 1, 3, 10, 30],
                "model__gamma": [
                    "scale",
                    0.01,
                    0.03,
                    0.1,
                    0.3,
                ],
            },
        ),
        "GradientBoosting": (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        GradientBoostingClassifier(
                            random_state=RANDOM_SEED
                        ),
                    ),
                ]
            ),
            {
                "model__n_estimators": [50, 100, 200],
                "model__learning_rate": [0.02, 0.05, 0.1],
                "model__max_depth": [1, 2],
                "model__min_samples_leaf": [2, 4, 8],
                "model__subsample": [0.7, 1.0],
            },
        ),
        "ExtraTrees": (
            Pipeline(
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
            ),
            {
                "model__max_depth": [4, 6, 8, None],
                "model__min_samples_leaf": [2, 4, 8],
                "model__max_features": ["sqrt", 0.5, 0.75],
            },
        ),
        "RandomForest": (
            Pipeline(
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
            ),
            {
                "model__max_depth": [4, 6, 8, None],
                "model__min_samples_leaf": [2, 4, 8],
                "model__max_features": ["sqrt", 0.5, 0.75],
            },
        ),
        "LogisticRegression": (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler()),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=5000,
                            class_weight="balanced",
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            {
                "model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
            },
        ),
        "HistGradientBoosting": (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        HistGradientBoostingClassifier(
                            random_state=RANDOM_SEED,
                            class_weight="balanced",
                        ),
                    ),
                ]
            ),
            {
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_iter": [100, 200],
                "model__max_leaf_nodes": [7, 15, 31],
                "model__l2_regularization": [0.0, 0.1, 1.0],
            },
        ),
    }

    all_results = []
    best_models = {}
    best_feature_columns = {}

    heading("TRAIN-ONLY REPEATED CV + VALIDATION COMPARISON")

    total_jobs = len(feature_sets) * len(model_specs)
    job_no = 0

    for feature_set_name, (X_train, X_val) in feature_sets.items():
        print()
        print("-" * 105)
        print(
            f"FEATURE SET: {feature_set_name} "
            f"({X_train.shape[1]} features)"
        )
        print("-" * 105)

        for model_name, (estimator, grid) in model_specs.items():
            job_no += 1
            print()
            print(
                f"[{job_no}/{total_jobs}] "
                f"{feature_set_name} + {model_name}"
            )

            start = time.time()

            search = GridSearchCV(
                estimator=estimator,
                param_grid=grid,
                scoring="f1_macro",
                cv=cv,
                n_jobs=-1,
                refit=True,
                verbose=0,
                error_score="raise",
            )

            search.fit(X_train, y_train)

            elapsed = time.time() - start

            val_pred = search.best_estimator_.predict(X_val)
            val_metrics = metrics(y_val, val_pred)

            print(
                f"  TRAIN repeated-CV Macro F1: "
                f"{search.best_score_ * 100:.2f}%"
            )
            print(
                f"  VALIDATION Accuracy: "
                f"{val_metrics['accuracy'] * 100:.2f}%"
            )
            print(
                f"  VALIDATION Balanced Acc: "
                f"{val_metrics['balanced_accuracy'] * 100:.2f}%"
            )
            print(
                f"  VALIDATION Macro F1: "
                f"{val_metrics['macro_f1'] * 100:.2f}%"
            )
            print(f"  Time: {elapsed:.1f} sec")

            key = f"{feature_set_name}__{model_name}"

            best_models[key] = search.best_estimator_
            best_feature_columns[key] = list(X_train.columns)

            all_results.append(
                {
                    "key": key,
                    "feature_set": feature_set_name,
                    "feature_count": int(X_train.shape[1]),
                    "model": model_name,
                    "train_cv_macro_f1": float(search.best_score_),
                    "validation_accuracy": val_metrics["accuracy"],
                    "validation_balanced_accuracy": val_metrics[
                        "balanced_accuracy"
                    ],
                    "validation_macro_f1": val_metrics["macro_f1"],
                    "validation_weighted_f1": val_metrics["weighted_f1"],
                    "validation_confusion_matrix": val_metrics[
                        "confusion_matrix"
                    ],
                    "best_params": search.best_params_,
                    "seconds": float(elapsed),
                }
            )

    results_df = pd.DataFrame(all_results)

    # Primary selection uses VALIDATION Macro F1. Tie breakers prefer
    # balanced accuracy, then TRAIN CV Macro F1.
    results_df = results_df.sort_values(
        by=[
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "train_cv_macro_f1",
            "validation_accuracy",
        ],
        ascending=False,
    ).reset_index(drop=True)

    results_df.to_csv(RESULTS_CSV, index=False)

    heading("DEVELOPMENT LEADERBOARD - TOP 12")

    table = results_df[
        [
            "feature_set",
            "model",
            "feature_count",
            "train_cv_macro_f1",
            "validation_accuracy",
            "validation_balanced_accuracy",
            "validation_macro_f1",
        ]
    ].head(12).copy()

    for col in [
        "train_cv_macro_f1",
        "validation_accuracy",
        "validation_balanced_accuracy",
        "validation_macro_f1",
    ]:
        table[col] = (table[col] * 100).round(2)

    print(table.to_string(index=False))

    winner = results_df.iloc[0]
    winner_key = str(winner["key"])
    winner_model = best_models[winner_key]
    winner_columns = best_feature_columns[winner_key]

    heading("BEST DEVELOPMENT CANDIDATE")

    print("Feature set:", winner["feature_set"])
    print("Model:", winner["model"])
    print("Feature count:", int(winner["feature_count"]))
    print(
        "TRAIN repeated-CV Macro F1:",
        f"{winner['train_cv_macro_f1'] * 100:.2f}%"
    )
    print(
        "VALIDATION Accuracy:",
        f"{winner['validation_accuracy'] * 100:.2f}%"
    )
    print(
        "VALIDATION Balanced Accuracy:",
        f"{winner['validation_balanced_accuracy'] * 100:.2f}%"
    )
    print(
        "VALIDATION Macro F1:",
        f"{winner['validation_macro_f1'] * 100:.2f}%"
    )
    print("Best parameters:", winner["best_params"])

    # Save the TRAIN-fitted development candidate only.
    # We intentionally do not refit on TRAIN+VALIDATION here because this
    # script is for development selection, not final TEST evaluation.
    package = {
        "model": winner_model,
        "feature_set": str(winner["feature_set"]),
        "model_name": str(winner["model"]),
        "feature_columns": winner_columns,
        "original_features": original_features,
        "selection_protocol": (
            "Repeated 5-fold stratified CV on TRAIN; candidate compared on "
            "VALIDATION; TEST deliberately not evaluated by this script."
        ),
        "train_cv_macro_f1": float(winner["train_cv_macro_f1"]),
        "validation_accuracy": float(winner["validation_accuracy"]),
        "validation_balanced_accuracy": float(
            winner["validation_balanced_accuracy"]
        ),
        "validation_macro_f1": float(
            winner["validation_macro_f1"]
        ),
    }

    joblib.dump(package, BEST_DEV_MODEL_PATH)

    report = {
        "test_evaluated": False,
        "protocol": package["selection_protocol"],
        "train_count": int(len(train)),
        "validation_count": int(len(val)),
        "original_features": original_features,
        "engineered_features": list(train_derived.columns),
        "best_candidate": package,
        "leaderboard": all_results,
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    summary = f"""
NEUROGUARD MRI FEATURE ENGINEERING - DEVELOPMENT RESULT
=======================================================

TEST SET:
  NOT EVALUATED

Best feature set:
  {winner['feature_set']}

Best model:
  {winner['model']}

Feature count:
  {int(winner['feature_count'])}

TRAIN repeated-CV Macro F1:
  {winner['train_cv_macro_f1'] * 100:.2f}%

VALIDATION:
  Accuracy:          {winner['validation_accuracy'] * 100:.2f}%
  Balanced Accuracy: {winner['validation_balanced_accuracy'] * 100:.2f}%
  Macro F1:          {winner['validation_macro_f1'] * 100:.2f}%

Development candidate:
  {BEST_DEV_MODEL_PATH}

Leaderboard:
  {RESULTS_CSV}

IMPORTANT:
  1. The TEST set was deliberately not evaluated.
  2. The current best_mri_classifier.joblib was NOT changed.
  3. Do NOT deploy this development candidate yet.
  4. Send this final result to ChatGPT first.
""".strip()

    REPORT_TXT.write_text(summary, encoding="utf-8")

    heading("COMPLETE")
    print(summary)


if __name__ == "__main__":
    main()
