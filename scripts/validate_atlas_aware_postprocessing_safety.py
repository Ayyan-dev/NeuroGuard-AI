"""
validate_atlas_aware_postprocessing_safety.py

FINAL SAFETY CHECK FOR ATLAS-AWARE POST-PROCESSING
==================================================

Purpose
-------
Validate that atlas-aware class-wise post-processing does not
aggressively damage otherwise useful U-Net predictions.

This script uses the EXISTING:

    raw_lcc_atlas_aware_comparison.csv

and the saved RAW / atlas-aware .npy predictions.

It checks:

1. RAW foreground volume
2. Atlas-aware foreground volume
3. Percentage of voxels retained
4. Percentage removed
5. Whether the final prediction becomes empty / near-empty
6. Whether both class 1 and class 2 remain present
7. Whether a RAW PASS becomes ATLAS REVIEW
8. Whether atlas-aware QC improves RAW REVIEW cases
9. Whether removal is excessively aggressive
10. Final safety PASS / REVIEW decision

IMPORTANT
---------
This script:
    - does NOT rerun registration
    - does NOT rerun U-Net
    - does NOT modify the predictions
    - does NOT change QC thresholds

Harvard-Oxford measurements remain engineering QC only,
NOT patient-specific segmentation accuracy.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


COMPARISON_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "adni_postprocessing_comparison"
    / "raw_lcc_atlas_aware_comparison.csv"
)


RAW_PREDICTION_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "adni_30_subject_pilot"
    / "predictions"
)


ATLAS_PREDICTION_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "adni_postprocessing_comparison"
    / "atlas_aware_predictions"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "atlas_aware_safety_validation"
)


VISUALIZATION_DIR = (
    OUTPUT_DIR
    / "visualizations"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


VISUALIZATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_CSV = (
    OUTPUT_DIR
    / "atlas_aware_safety_results.csv"
)


SUMMARY_TXT = (
    OUTPUT_DIR
    / "atlas_aware_safety_summary.txt"
)


# =============================================================================
# SAFETY THRESHOLDS
# =============================================================================
#
# These are engineering safeguards only.
#
# =============================================================================

MIN_FINAL_FOREGROUND = 150

MIN_RETAINED_FRACTION = 0.25

MAX_REMOVED_FRACTION = 0.75

MAX_PASS_TO_REVIEW_ALLOWED = 0


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 100)
    print(text)
    print("=" * 100)


def class_counts(prediction):

    return {
        "background":
            int(
                np.sum(
                    prediction == 0
                )
            ),

        "class1":
            int(
                np.sum(
                    prediction == 1
                )
            ),

        "class2":
            int(
                np.sum(
                    prediction == 2
                )
            ),

        "foreground":
            int(
                np.sum(
                    prediction > 0
                )
            ),
    }


def best_slice(prediction):

    foreground = (
        prediction > 0
    )

    counts = foreground.sum(
        axis=(
            0,
            1
        )
    )

    if np.max(
        counts
    ) == 0:

        return (
            prediction.shape[2]
            //
            2
        )

    return int(
        np.argmax(
            counts
        )
    )


# =============================================================================
# LOAD COMPARISON TABLE
# =============================================================================

if not COMPARISON_CSV.exists():

    raise FileNotFoundError(
        f"Comparison CSV missing:\n"
        f"{COMPARISON_CSV}"
    )


df = pd.read_csv(
    COMPARISON_CSV
)


heading(
    "ATLAS-AWARE POST-PROCESSING SAFETY VALIDATION"
)


print(
    "Rows:",
    len(
        df
    )
)


print(
    "Expected predictions:",
    60
)


# =============================================================================
# VALIDATE EXPECTED COLUMNS
# =============================================================================

required_columns = [
    "PTID",
    "DIAGNOSIS",
    "SIDE",
    "RAW_QC",
    "RAW_FLAGS",
    "RAW_FOREGROUND",
    "RAW_COMPONENTS",
    "RAW_CENTROID_DISTANCE",
    "RAW_ATLAS_OVERLAP",
    "RAW_NEAR_ATLAS",
    "ATLAS_QC",
    "ATLAS_FLAGS",
    "ATLAS_FOREGROUND",
    "ATLAS_COMPONENTS",
    "ATLAS_CENTROID_DISTANCE",
    "ATLAS_OVERLAP",
    "ATLAS_NEAR_ATLAS",
    "CLASS1_COMPONENTS",
    "CLASS1_SELECTED_SIZE",
    "CLASS1_SELECTED_NEAR_ATLAS",
    "CLASS2_COMPONENTS",
    "CLASS2_SELECTED_SIZE",
    "CLASS2_SELECTED_NEAR_ATLAS",
    "RAW_REVIEW_TO_ATLAS_PASS",
]


missing_columns = [
    column
    for column
    in required_columns
    if column not in df.columns
]


if missing_columns:

    raise RuntimeError(
        "Missing expected columns:\n"
        +
        "\n".join(
            missing_columns
        )
    )


# =============================================================================
# ANALYZE EACH PREDICTION
# =============================================================================

rows = []

visual_records = []


for _, row in df.iterrows():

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


    side = str(
        row[
            "SIDE"
        ]
    )


    heading(
        f"{ptid} | {diagnosis} | {side}"
    )


    raw_path = (
        RAW_PREDICTION_ROOT
        /
        ptid
        /
        f"{ptid}_{side.lower()}_prediction.npy"
    )


    atlas_path = (
        ATLAS_PREDICTION_ROOT
        /
        ptid
        /
        f"{ptid}_{side.lower()}_atlas_aware.npy"
    )


    print(
        "RAW:"
    )

    print(
        raw_path
    )


    print(
        "ATLAS-AWARE:"
    )

    print(
        atlas_path
    )


    if not raw_path.exists():

        print(
            "ERROR: raw prediction missing."
        )

        continue


    if not atlas_path.exists():

        print(
            "ERROR: atlas-aware prediction missing."
        )

        continue


    raw_prediction = np.load(
        raw_path
    )


    atlas_prediction = np.load(
        atlas_path
    )


    if raw_prediction.shape != (
        64,
        64,
        64
    ):

        raise RuntimeError(
            f"Unexpected RAW shape: "
            f"{raw_prediction.shape}"
        )


    if atlas_prediction.shape != (
        64,
        64,
        64
    ):

        raise RuntimeError(
            f"Unexpected ATLAS shape: "
            f"{atlas_prediction.shape}"
        )


    raw_counts = class_counts(
        raw_prediction
    )


    atlas_counts = class_counts(
        atlas_prediction
    )


    raw_foreground = (
        raw_counts[
            "foreground"
        ]
    )


    atlas_foreground = (
        atlas_counts[
            "foreground"
        ]
    )


    if raw_foreground > 0:

        retained_fraction = float(
            atlas_foreground
            /
            raw_foreground
        )

    else:

        retained_fraction = 0.0


    removed_fraction = float(
        1.0
        -
        retained_fraction
    )


    if removed_fraction < 0:

        removed_fraction = 0.0


    class1_present = (
        atlas_counts[
            "class1"
        ]
        >
        0
    )


    class2_present = (
        atlas_counts[
            "class2"
        ]
        >
        0
    )


    both_classes_present = (
        class1_present
        and
        class2_present
    )


    near_empty = (
        atlas_foreground
        <
        MIN_FINAL_FOREGROUND
    )


    aggressive_removal = (
        retained_fraction
        <
        MIN_RETAINED_FRACTION
    )


    too_much_removed = (
        removed_fraction
        >
        MAX_REMOVED_FRACTION
    )


    raw_pass_to_atlas_review = (
        row[
            "RAW_QC"
        ]
        ==
        "PASS"
        and
        row[
            "ATLAS_QC"
        ]
        ==
        "REVIEW"
    )


    raw_review_to_atlas_pass = (
        row[
            "RAW_QC"
        ]
        ==
        "REVIEW"
        and
        row[
            "ATLAS_QC"
        ]
        ==
        "PASS"
    )


    safety_flags = []


    if near_empty:

        safety_flags.append(
            "FINAL_MASK_NEAR_EMPTY"
        )


    if not both_classes_present:

        safety_flags.append(
            "MISSING_CLASS_AFTER_PROCESSING"
        )


    if aggressive_removal:

        safety_flags.append(
            "LOW_RETAINED_FRACTION"
        )


    if too_much_removed:

        safety_flags.append(
            "EXCESSIVE_REMOVAL"
        )


    if raw_pass_to_atlas_review:

        safety_flags.append(
            "RAW_PASS_BECAME_REVIEW"
        )


    if len(
        safety_flags
    ) == 0:

        safety_label = "PASS"

    else:

        safety_label = "REVIEW"


    print()
    print(
        "RAW foreground:",
        raw_foreground
    )


    print(
        "ATLAS foreground:",
        atlas_foreground
    )


    print(
        "Retained fraction:",
        f"{retained_fraction:.4f}"
    )


    print(
        "Removed fraction:",
        f"{removed_fraction:.4f}"
    )


    print(
        "Class 1 voxels:",
        atlas_counts[
            "class1"
        ]
    )


    print(
        "Class 2 voxels:",
        atlas_counts[
            "class2"
        ]
    )


    print(
        "Both classes present:",
        both_classes_present
    )


    print(
        "RAW QC:",
        row[
            "RAW_QC"
        ]
    )


    print(
        "ATLAS QC:",
        row[
            "ATLAS_QC"
        ]
    )


    print(
        "RAW REVIEW -> ATLAS PASS:",
        raw_review_to_atlas_pass
    )


    print(
        "RAW PASS -> ATLAS REVIEW:",
        raw_pass_to_atlas_review
    )


    print(
        "Safety:",
        safety_label
    )


    if safety_flags:

        print(
            "Safety flags:"
        )

        for flag in safety_flags:

            print(
                " -",
                flag
            )


    rows.append(
        {

            "PTID":
                ptid,

            "DIAGNOSIS":
                diagnosis,

            "SIDE":
                side,

            "RAW_QC":
                row[
                    "RAW_QC"
                ],

            "ATLAS_QC":
                row[
                    "ATLAS_QC"
                ],

            "RAW_FOREGROUND":
                raw_foreground,

            "ATLAS_FOREGROUND":
                atlas_foreground,

            "RETAINED_FRACTION":
                retained_fraction,

            "REMOVED_FRACTION":
                removed_fraction,

            "ATLAS_CLASS1_VOXELS":
                atlas_counts[
                    "class1"
                ],

            "ATLAS_CLASS2_VOXELS":
                atlas_counts[
                    "class2"
                ],

            "BOTH_CLASSES_PRESENT":
                both_classes_present,

            "FINAL_MASK_NEAR_EMPTY":
                near_empty,

            "AGGRESSIVE_REMOVAL":
                aggressive_removal,

            "EXCESSIVE_REMOVAL":
                too_much_removed,

            "RAW_PASS_TO_ATLAS_REVIEW":
                raw_pass_to_atlas_review,

            "RAW_REVIEW_TO_ATLAS_PASS":
                raw_review_to_atlas_pass,

            "RAW_NEAR_ATLAS":
                row[
                    "RAW_NEAR_ATLAS"
                ],

            "ATLAS_NEAR_ATLAS":
                row[
                    "ATLAS_NEAR_ATLAS"
                ],

            "RAW_CENTROID_DISTANCE":
                row[
                    "RAW_CENTROID_DISTANCE"
                ],

            "ATLAS_CENTROID_DISTANCE":
                row[
                    "ATLAS_CENTROID_DISTANCE"
                ],

            "SAFETY_FLAGS":
                ";".join(
                    safety_flags
                ),

            "SAFETY_LABEL":
                safety_label,
        }
    )


    if (
        safety_label
        ==
        "REVIEW"
        or
        row[
            "RAW_QC"
        ]
        ==
        "REVIEW"
    ):

        visual_records.append(
            {

                "PTID":
                    ptid,

                "DIAGNOSIS":
                    diagnosis,

                "SIDE":
                    side,

                "RAW":
                    raw_prediction,

                "ATLAS":
                    atlas_prediction,

                "RAW_QC":
                    row[
                        "RAW_QC"
                    ],

                "ATLAS_QC":
                    row[
                        "ATLAS_QC"
                    ],

                "SAFETY":
                    safety_label,

                "RETAINED":
                    retained_fraction,

                "REMOVED":
                    removed_fraction,
            }
        )


# =============================================================================
# SAVE TABLE
# =============================================================================

results_df = pd.DataFrame(
    rows
)


results_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# =============================================================================
# SAFETY SUMMARY
# =============================================================================

heading(
    "SAFETY SUMMARY"
)


print(
    results_df[
        [
            "PTID",
            "DIAGNOSIS",
            "SIDE",
            "RAW_QC",
            "ATLAS_QC",
            "RAW_FOREGROUND",
            "ATLAS_FOREGROUND",
            "RETAINED_FRACTION",
            "REMOVED_FRACTION",
            "BOTH_CLASSES_PRESENT",
            "SAFETY_LABEL",
        ]
    ].to_string(
        index=False
    )
)


# =============================================================================
# COUNTS
# =============================================================================

heading(
    "SAFETY COUNTS"
)


print(
    results_df[
        "SAFETY_LABEL"
    ].value_counts()
)


# =============================================================================
# RAW PASS -> REVIEW CHECK
# =============================================================================

heading(
    "RAW PASS → ATLAS REVIEW"
)


pass_to_review = results_df[
    results_df[
        "RAW_PASS_TO_ATLAS_REVIEW"
    ]
    ==
    True
]


print(
    "Count:",
    len(
        pass_to_review
    )
)


if len(
    pass_to_review
) > 0:

    print()

    print(
        pass_to_review[
            [
                "PTID",
                "DIAGNOSIS",
                "SIDE",
                "RAW_FOREGROUND",
                "ATLAS_FOREGROUND",
                "RETAINED_FRACTION",
                "SAFETY_FLAGS",
            ]
        ].to_string(
            index=False
        )
    )


# =============================================================================
# RAW REVIEW -> PASS
# =============================================================================

heading(
    "RAW REVIEW → ATLAS PASS"
)


review_to_pass = results_df[
    results_df[
        "RAW_REVIEW_TO_ATLAS_PASS"
    ]
    ==
    True
]


print(
    "Count:",
    len(
        review_to_pass
    )
)


if len(
    review_to_pass
) > 0:

    print()

    print(
        review_to_pass[
            [
                "PTID",
                "DIAGNOSIS",
                "SIDE",
                "RETAINED_FRACTION",
                "RAW_NEAR_ATLAS",
                "ATLAS_NEAR_ATLAS",
                "RAW_CENTROID_DISTANCE",
                "ATLAS_CENTROID_DISTANCE",
            ]
        ].to_string(
            index=False
        )
    )


# =============================================================================
# AGGRESSIVE REMOVAL CASES
# =============================================================================

heading(
    "AGGRESSIVE REMOVAL CASES"
)


aggressive = results_df[
    results_df[
        "AGGRESSIVE_REMOVAL"
    ]
    ==
    True
]


if len(
    aggressive
) == 0:

    print(
        "No prediction retained less than "
        f"{MIN_RETAINED_FRACTION:.0%} "
        "of its original foreground."
    )

else:

    print(
        aggressive[
            [
                "PTID",
                "DIAGNOSIS",
                "SIDE",
                "RAW_FOREGROUND",
                "ATLAS_FOREGROUND",
                "RETAINED_FRACTION",
                "REMOVED_FRACTION",
                "RAW_QC",
                "ATLAS_QC",
            ]
        ].to_string(
            index=False
        )
    )


# =============================================================================
# CLASS LOSS CHECK
# =============================================================================

heading(
    "MISSING CLASS CHECK"
)


missing_class = results_df[
    results_df[
        "BOTH_CLASSES_PRESENT"
    ]
    ==
    False
]


print(
    "Cases missing class 1 or class 2:",
    len(
        missing_class
    )
)


if len(
    missing_class
) > 0:

    print()

    print(
        missing_class[
            [
                "PTID",
                "DIAGNOSIS",
                "SIDE",
                "ATLAS_CLASS1_VOXELS",
                "ATLAS_CLASS2_VOXELS",
                "RAW_QC",
                "ATLAS_QC",
            ]
        ].to_string(
            index=False
        )
    )


# =============================================================================
# FINAL ATLAS REVIEW CASES
# =============================================================================

heading(
    "ATLAS-AWARE PREDICTIONS STILL REVIEW"
)


still_review = results_df[
    results_df[
        "ATLAS_QC"
    ]
    ==
    "REVIEW"
]


print(
    "Count:",
    len(
        still_review
    )
)


if len(
    still_review
) > 0:

    print()

    print(
        still_review[
            [
                "PTID",
                "DIAGNOSIS",
                "SIDE",
                "RAW_QC",
                "ATLAS_QC",
                "RETAINED_FRACTION",
                "ATLAS_NEAR_ATLAS",
                "ATLAS_CENTROID_DISTANCE",
                "SAFETY_LABEL",
            ]
        ].to_string(
            index=False
        )
    )


# =============================================================================
# METRIC SUMMARY
# =============================================================================

heading(
    "MEAN SAFETY METRICS"
)


print(
    "Mean retained fraction:",
    f"{results_df['RETAINED_FRACTION'].mean():.4f}"
)


print(
    "Mean removed fraction:",
    f"{results_df['REMOVED_FRACTION'].mean():.4f}"
)


print(
    "Minimum retained fraction:",
    f"{results_df['RETAINED_FRACTION'].min():.4f}"
)


print(
    "Maximum removed fraction:",
    f"{results_df['REMOVED_FRACTION'].max():.4f}"
)


# =============================================================================
# VISUALIZATION PAGES
# =============================================================================

heading(
    "CREATING SAFETY REVIEW VISUALIZATIONS"
)


ROWS_PER_PAGE = 5


page_number = 1


for start in range(
    0,
    len(
        visual_records
    ),
    ROWS_PER_PAGE
):

    page_records = visual_records[
        start:
        start
        +
        ROWS_PER_PAGE
    ]


    if len(
        page_records
    ) == 0:

        continue


    fig, axes = plt.subplots(
        len(
            page_records
        ),
        3,
        figsize=(
            12,
            3.5
            *
            len(
                page_records
            )
        )
    )


    if len(
        page_records
    ) == 1:

        axes = np.expand_dims(
            axes,
            axis=0
        )


    for row_index, record in enumerate(
        page_records
    ):

        raw = record[
            "RAW"
        ]


        atlas_prediction = record[
            "ATLAS"
        ]


        z = best_slice(
            raw
        )


        axes[
            row_index,
            0
        ].imshow(
            raw[
                :,
                :,
                z
            ],
            vmin=0,
            vmax=2
        )


        axes[
            row_index,
            0
        ].set_title(
            f"{record['PTID']} | "
            f"{record['DIAGNOSIS']} | "
            f"{record['SIDE']}\n"
            f"RAW QC={record['RAW_QC']}",
            fontsize=9
        )


        axes[
            row_index,
            0
        ].axis(
            "off"
        )


        axes[
            row_index,
            1
        ].imshow(
            atlas_prediction[
                :,
                :,
                z
            ],
            vmin=0,
            vmax=2
        )


        axes[
            row_index,
            1
        ].set_title(
            f"ATLAS QC={record['ATLAS_QC']}\n"
            f"Retained="
            f"{record['RETAINED']:.2f}",
            fontsize=9
        )


        axes[
            row_index,
            1
        ].axis(
            "off"
        )


        removed = np.logical_and(
            raw > 0,
            atlas_prediction == 0
        )


        axes[
            row_index,
            2
        ].imshow(
            removed[
                :,
                :,
                z
            ],
            cmap="gray"
        )


        axes[
            row_index,
            2
        ].set_title(
            f"Removed="
            f"{record['REMOVED']:.2f}\n"
            f"Safety="
            f"{record['SAFETY']}",
            fontsize=9
        )


        axes[
            row_index,
            2
        ].axis(
            "off"
        )


    plt.suptitle(
        "Atlas-Aware Post-Processing Safety Validation\n"
        f"Page {page_number}",
        fontsize=15
    )


    plt.tight_layout(
        rect=[
            0,
            0,
            1,
            0.97
        ]
    )


    output_path = (
        VISUALIZATION_DIR
        /
        f"atlas_safety_page_{page_number}.png"
    )


    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )


    plt.close(
        fig
    )


    print(
        "Saved:",
        output_path
    )


    page_number += 1


# =============================================================================
# FINAL COUNTS
# =============================================================================

safety_pass_count = int(
    np.sum(
        results_df[
            "SAFETY_LABEL"
        ]
        ==
        "PASS"
    )
)


safety_review_count = int(
    np.sum(
        results_df[
            "SAFETY_LABEL"
        ]
        ==
        "REVIEW"
    )
)


pass_to_review_count = int(
    np.sum(
        results_df[
            "RAW_PASS_TO_ATLAS_REVIEW"
        ]
        ==
        True
    )
)


review_to_pass_count = int(
    np.sum(
        results_df[
            "RAW_REVIEW_TO_ATLAS_PASS"
        ]
        ==
        True
    )
)


missing_class_count = int(
    np.sum(
        results_df[
            "BOTH_CLASSES_PRESENT"
        ]
        ==
        False
    )
)


aggressive_count = int(
    np.sum(
        results_df[
            "AGGRESSIVE_REMOVAL"
        ]
        ==
        True
    )
)


# =============================================================================
# SAVE SUMMARY
# =============================================================================

with open(
    SUMMARY_TXT,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "ATLAS-AWARE POST-PROCESSING SAFETY SUMMARY\n"
    )

    file.write(
        "=" * 80
        +
        "\n\n"
    )

    file.write(
        f"Total predictions: "
        f"{len(results_df)}\n\n"
    )

    file.write(
        f"Safety PASS: "
        f"{safety_pass_count}\n"
    )

    file.write(
        f"Safety REVIEW: "
        f"{safety_review_count}\n\n"
    )

    file.write(
        f"RAW PASS -> ATLAS REVIEW: "
        f"{pass_to_review_count}\n"
    )

    file.write(
        f"RAW REVIEW -> ATLAS PASS: "
        f"{review_to_pass_count}\n\n"
    )

    file.write(
        f"Missing-class cases: "
        f"{missing_class_count}\n"
    )

    file.write(
        f"Aggressive-removal cases: "
        f"{aggressive_count}\n\n"
    )

    file.write(
        f"Mean retained fraction: "
        f"{results_df['RETAINED_FRACTION'].mean():.4f}\n"
    )

    file.write(
        f"Minimum retained fraction: "
        f"{results_df['RETAINED_FRACTION'].min():.4f}\n"
    )

    file.write(
        f"Maximum removed fraction: "
        f"{results_df['REMOVED_FRACTION'].max():.4f}\n"
    )


# =============================================================================
# FINAL INTERPRETATION
# =============================================================================

heading(
    "FINAL SAFETY INTERPRETATION"
)


print(
    "Total predictions:",
    len(
        results_df
    )
)


print(
    "Safety PASS:",
    safety_pass_count
)


print(
    "Safety REVIEW:",
    safety_review_count
)


print()


print(
    "RAW PASS -> ATLAS REVIEW:",
    pass_to_review_count
)


print(
    "RAW REVIEW -> ATLAS PASS:",
    review_to_pass_count
)


print()


print(
    "Missing-class cases:",
    missing_class_count
)


print(
    "Aggressive-removal cases:",
    aggressive_count
)


print()


if (
    pass_to_review_count
    ==
    MAX_PASS_TO_REVIEW_ALLOWED
    and
    missing_class_count
    ==
    0
    and
    aggressive_count
    ==
    0
):

    print(
        "Atlas-aware post-processing passed the current "
        "safety checks."
    )

    print(
        "No previously PASS prediction was degraded to REVIEW."
    )

    print(
        "No hippocampal subregion class was removed."
    )

    print(
        "No prediction was excessively reduced."
    )

    print()

    print(
        "If the safety montage also looks reasonable, "
        "the atlas-aware rule can be frozen for the next stage."
    )

else:

    print(
        "Atlas-aware post-processing needs additional review "
        "before being frozen."
    )

    print(
        "At least one safety condition was triggered."
    )


print()

print(
    "Results:"
)

print(
    OUTPUT_CSV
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
    "Visualizations:"
)

print(
    VISUALIZATION_DIR
)


print()

print(
    "IMPORTANT:"
)

print(
    "This is the final engineering safety check "
    "for the 30-subject pilot."
)

print(
    "Do not run the full 432 scans until this result is reviewed."
)

print()

print(
    "Atlas-aware post-processing safety validation complete!"
)