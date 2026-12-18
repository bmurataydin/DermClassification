# external_validation

External validation on two public dermoscopic datasets (HIBA and PH2), fixed-specificity operating points, a frozen
ResNet-34 baseline and fine-tuned deep reference models. The fitted
pipelines of `evaluation/models/` are applied without retraining; the helpers of `evaluation/eval_common.py` are used.

```
external_validation/
├── scripts/   # ext_common.py = paths and helpers
├── outputs/   # written by the scripts
├── logs/      # console output
└── models/    # weights of the deep reference models (written by deep_models_train*.py)
```

Public data are kept in `external_public/` at the repository root: `HIBA/raw/` (downloaded metadata and images),
`PH2/raw/PH2Dataset/` (PH2 as obtained), `ISIC_collections/raw/` (identifiers of other ISIC collections) and
`*/derived/` (MedSAM-2 masks, pre-processed images, feature tables). Only the feature tables are in the repository.

Each script is run from `external_validation/scripts` (`python <script>.py`) and writes to `../outputs`.
The evaluation scripts are run first.

| Script (in run order) | Paper items | Outputs |
|---|---|---|
| `hiba_metadata_overlap.py` | HIBA metadata (ISIC collections 176 and 251); identifier overlap with the ISIC pool and the development subset (Tables S12, S13) | `HIBA_ISIC_overlap.xlsx` |
| `hiba_download.py` | download of the 1,280 dermoscopic HIBA images | `external_public/HIBA/raw/images/` |
| `hiba_eligibility_overlap.py` | HIBA eligibility flow and perceptual-hash distances to the ISIC pool and the development images (Table S13) | `HIBA_eligibility.csv`, `HIBA_eligibility_flow.csv` |
| `hiba_medsam2_segment.py` | MedSAM-2 masks of the eligible HIBA images | `external_public/HIBA/derived/medsam2_masks/` |
| `hiba_preprocess_features.py` | pre-processing and features of the HIBA images | `external_public/HIBA/derived/` |
| `ph2_prepare.py` | PH2 labels, eligibility flow, perceptual-hash distances (Table S13), MedSAM-2 masks, Dice and IoU with the expert masks (Table S19) | `PH2_eligibility_and_masks.csv`, `PH2_eligibility_flow.csv` |
| `ph2_preprocess_features.py` | pre-processing and features of the PH2 images with expert and MedSAM-2 masks | `external_public/PH2/derived/` |
| `isic_collections_overlap.py` | overlap of the ISIC pool and the development subset with other ISIC collections (Table S12) | `ISIC_collections_overlap.xlsx` |
| `strh_medsam2_dice.py` | Dice and IoU of the STRH MedSAM-2 masks with the dermatologist-defined masks (Table S19) | `STRH_medsam2_dice.csv` (image level) |
| `frozen_resnet34_baseline.py` | frozen ImageNet ResNet-34 + logistic regression (Table S16) | `frozen_resnet34_LR_per_image_probabilities.csv` |
| `hiba_external_test.py` | HIBA probabilities of the analysis set (one image per lesion) | `HIBA_external_validation.xlsx` |
| `ph2_external_test.py` | PH2 probabilities with expert-defined and MedSAM-2 masks | `PH2_external_validation.xlsx` |
| `external_results_tables.py` | Tables 13, S13, S15, S16, S19; expert-defined vs MedSAM-2 masks on PH2 (paired DeLong test, Section 3.1) | `external_results_tables.xlsx`, `external_per_image_all_datasets.csv` |
| `hiba_reference_standard.py` | reference standard of the HIBA analysis set (Section 3.3) | `HIBA_reference_standard.xlsx` |
| `subtype_shift_analysis.py` | Table S18; chi-square test of the malignant subtype distribution | `subtype_composition_and_shift.xlsx` |
| `internal_ranking.py` | Table 7; texture LRL2 vs spatial ensemble (paired DeLong test) | `internal_ranking.xlsx` |
| `duplicates_effect.py` | Table S11 | `duplicates_effect.xlsx` |
| `supplementary_file2.py` | Supplementary File 2 | `Supplementary_File_2_ISIC_image_IDs.csv` |
| `feature_reproducibility.py` | repeated feature extraction (Section S3) | `feature_reextraction_reproducibility.csv` |
| `deep_models_train.py`, `deep_models_train_parallel.py` | fine-tuning of the deep reference models (seeds 42-44); `deep_models_train_parallel.py` runs the same training with a parallel data loader (Table S17, †) | `models/`, `outputs/deep_probs/` |
| `deep_models_analysis.py` | Tables 14, S20 | `deep_models_results.xlsx`, `deep_models_seedavg_probabilities.csv` |
| `table_s17_training_settings.py` | Table S17 | `Table_S17_deep_training_settings.xlsx` |
| `figure2_external_roc.py` | Figure 2 | `Figure2_external_ROC.{png,pdf,tif}` |
| `supplementary_file3.py` | Supplementary File 3 | `Supplementary_File_3_public_external_per_image.csv` |

Files with image-level STRH results (`STRH_medsam2_dice.csv`, `external_per_image_all_datasets.csv`,
`deep_probs/`, `frozen_resnet34_LR_per_image_probabilities.csv`) are not part of the repository.
