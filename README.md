# DermClassification

Code, feature tables and trained models of the study
**"Transparent Skin Lesion Classification Using Expert-Guided Features and External Clinical Validation"**.

Interpretable classifiers are trained on expert-guided texture, histogram, shape and frequency-domain features of a
quality-controlled subset of 2,000 ISIC dermoscopic images segmented with MedSAM-2. The final models are tested without
retraining on a private clinical dermoscopic dataset (STRH, 772 images) and on two public dermoscopic datasets (HIBA
and PH2). Deep networks trained on the same ISIC images are evaluated on the same external images.

## Repository layout

```
DermClassification/
├── ISIC_API.py, ISIC_GET.py        # query and download of the ISIC image pool (ISIC Archive API)
├── auto_segment.py                 # MedSAM-2 lesion segmentation (one positive point prompt at the image centre)
├── remove_hair.py, preprocess.py   # hair removal, resizing to 256 x 256, lesion masking
├── feature_extract.py              # texture, histogram, shape and frequency-domain features
├── matlab2python/                  # feature functions (GLCM, GLRLM, NGTDM, histogram, shape, zigzag scan)
├── dataset_features/               # feature tables of the 2,000 ISIC development images
├── external_public/HIBA/derived/features/, external_public/PH2/derived/features/
│                                   # feature tables of the HIBA and PH2 images
├── evaluation/                     # internal validation on ISIC and external validation on STRH (evaluation/README.md)
│   └── models/                     #   fitted pipelines of all classifiers and feature configurations
└── external_validation/            # HIBA, PH2, frozen ResNet-34 baseline, deep reference models
                                    # (external_validation/README.md)
```

All paths are relative to the repository root.

## Data (not included)

| Dataset | Use | Access |
|---|---|---|
| ISIC Archive (2,000 images) | training, cross-validation, hold-out test | public; identifiers, split and identical-image groups in Supplementary File 2 |
| STRH (772 dermoscopic images) | external validation | not public (patient privacy); available from the corresponding author upon reasonable request, in accordance with the ethics approval of the study |
| HIBA (ISIC Archive collection 176) | external validation | public, https://doi.org/10.34970/432362 (CC BY 4.0) |
| PH2 | external validation | public mirror, https://www.kaggle.com/datasets/spacesurfer/ph2-dataset, in `external_public/PH2/raw/PH2Dataset/` |

MedSAM-2 (https://github.com/bowang-lab/MedSAM2) and its checkpoint `MedSAM2_latest.pt` are expected in `MedSAM2/`.

## Reproducing the results

1. ISIC image pool: `python ISIC_API.py` (metadata of up to 10,000 malignant and as many benign dermoscopic images,
   `isic_metadata.csv`) and `python ISIC_GET.py` (images in `dataset/benign`, `dataset/malignant`).
2. Segmentation and pre-processing: `python auto_segment.py dataset dataset_segmented` and
   `python preprocess.py dataset dataset_segmented dataset_preprocessed`.
3. Features: `python feature_extract.py <benign_dir> <malignant_dir> dataset_features`, applied to the pre-processed
   images of the 2,000 development images (Supplementary File 2). The colour quantization of
   `feature_extract.preprocess_image` uses unseeded k-means, so re-extracted features differ slightly from the
   tables in `dataset_features/` (Section S3 of the supplementary material); the reported results are reproduced
   from the tables in the repository.
4. STRH (images in `private_dataset/{benign,malignant}`, dermatologist-defined masks in
   `private_dataset/mask/<image>.png`, labels in `private_dataset/GoruntuBilgileri_GT.xlsx`):
   - dermatologist-defined masks: `python preprocess.py private_dataset private_dataset/mask private_dataset/dataset_preprocessed --png-masks`,
     then `python feature_extract.py private_dataset/dataset_preprocessed/benign private_dataset/dataset_preprocessed/malignant private_dataset/dataset_features`;
   - MedSAM-2 masks: `python auto_segment.py private_dataset private_dataset_segmented`,
     `python preprocess.py private_dataset private_dataset_segmented private_dataset_preprocessed`, then
     `python feature_extract.py private_dataset_preprocessed/benign private_dataset_preprocessed/malignant private_dataset_features`.
5. The scripts of `evaluation/`, then those of `external_validation/scripts/`, in the order given in their READMEs.

## Environment

Python 3.10 with the packages of `requirements.txt`. A CUDA GPU is needed for MedSAM-2 and the deep networks.

## Privacy

No image-level information of the STRH dataset (images, identifiers, record numbers, demographic data, per-image
results) is included in the repository.
