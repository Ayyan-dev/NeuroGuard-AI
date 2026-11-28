NEUROGUARD AI - CURRENT SCRIPT STRUCTURE
========================================

ACTIVE DATA PREPARATION
-----------------------
01_create_clinical_master.py
02_create_mri_metadata.py
03_create_multimodal_master.py
create_deduplicated_mri_dataset.py
create_patient_level_splits.py


FINAL HIPPOCAMPUS / MRI PIPELINE
--------------------------------
hippocampus_unet3d.py
train_hippocampus_unet.py
run_full_432_adni_hippocampus_pipeline.py
validate_atlas_aware_postprocessing_safety.py


FINAL MRI CLASSIFICATION
------------------------
train_mri_dementia_classifier.py
finalize_mri_qc_aware_models.py


CURRENT SELECTED MRI MODEL
--------------------------
Gradient Boosting baseline using 8 hippocampal features.

Test accuracy:
53.45%

Macro F1:
0.4771


NEW DEVELOPMENT
---------------
clinical/
    Clinical/tabular modeling scripts go here.

multimodal/
    Multimodal fusion scripts will go here later.

explainability/
    Explainability scripts will go here later.


ARCHIVE
-------
archive/registration_experiments
archive/hippocampus_experiments
archive/old_mri_models
archive/dataset_checks
archive/old_splits_and_loaders
archive/visualizations


IMPORTANT
---------
Archived scripts are NOT deleted.

They are retained as FYP experimental evidence and can be restored
if required.
