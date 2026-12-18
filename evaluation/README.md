# evaluation

Internal validation of the classifiers on the 2,000 ISIC development images and external validation of the final
models on the private clinical dataset (STRH). Feature tables: `dataset_features/` (ISIC),
`private_dataset/dataset_features/` (STRH, dermatologist-defined masks), `private_dataset_features/` (STRH, MedSAM-2 masks).

```
evaluation/
├── *.py      # eval_common.py = paths, classifiers, feature configurations, ISIC split, metrics, DeLong test
├── models/   # fitted pipelines (scaler + feature selection + classifier); all__ENS.pkl = 30-feature ensemble
└── outputs/  # written by the scripts
```

Each script is run from this folder (`cd evaluation`, `python <script>.py`) and writes to `outputs/`.

| Script (in run order) | Paper items | Outputs |
|---|---|---|
| `internal_validation.py` | Tables S1b (selected 30 features), S2-S8, S10 (ISIC rows); input of Table 7; fitted pipelines | `models/*.pkl`, `internal_validation.xlsx`, `internal_oof_probabilities.csv`, `internal_holdout_probabilities.csv`, `selected_30_features.csv` |
| `strh_external_validation.py` | Tables 8-12, S10 (STRH rows) | `strh_external_validation.xlsx`, `external_per_image_predictions_final_models.csv` (STRH, image level) |
| `isic_duplicates.py` | groups of identical images in the development subset (Table S11, Supplementary File 2) | `isic_phash_duplicates.csv` |
| `isic_metadata.py` | ISIC metadata; lesion and patient identifiers shared by the training and hold-out subsets (Table S14) | `isic_metadata_raw.jsonl`, `isic_lesion_patient_ids.xlsx` |
| `grouped_split_sensitivity.py` | Table S14 | `lesion_grouped_sensitivity.xlsx` |
| `runtime_analysis.py` | Table S9 | `runtime_analysis.xlsx` |
