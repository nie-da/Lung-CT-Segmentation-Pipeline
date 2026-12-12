
# Lung-CT-Segmentation-Pipeline

# Automated DICOM Ingestion and Preprocessing Pipeline for Deep Learning

**Clinical Data Engineering Repository — Production-grade pipeline for ingesting raw DICOM CT data, decoding 1-bit SEG masks, and aligning 3D volumes for deep learning.**

## Overview

This repository contains the data preprocessing pipeline for medical image segmentation, specifically tested on the **RIDER Lung CT** dataset (The Cancer Imaging Archive). 

Bridging the gap between academic research (pre-processed `.npy` or `.png` files) and industry requirements, this pipeline handles the "messy reality" of raw clinical DICOM data. It provides:

1. **Hierarchical Data Ingestion**
   * Recursively groups multi-patient, multi-study, and multi-series DICOM files.
   * Utilizes `pathlib` and DICOM headers (`SeriesInstanceUID`) to prevent filename-based sorting errors.

2. **Spatial Geometry QA (Quality Assurance)**
   * Calculates 3D physical distances between slices using `ImagePositionPatient[2]`.
   * Automatically detects interlaced acquisitions or missing slices (gaps) and logs anomalies to a JSON file without discarding the clinical volume.

3. **Advanced SEG Parsing**
   * Bypasses high-level libraries to manually decode 1-bit packed DICOM SEG (Segmentation) objects using `np.unpackbits`.
   * Extracts tumor masks and maps them to the corresponding CT slices.

4. **Spatial Registration**
   * Aligns 2D SEG mask frames to 3D CT volumes using physical Z-coordinates (with a 0.1mm tolerance) rather than relying on `InstanceNumber` or `SOPInstanceUID` drift.

## Installation

### Core Dependencies
```bash
pip install pydicom numpy matplotlib scipy tqdm
```

## Repository Structure

```text
Lung-CT-Segmentation-Pipeline/
├── 3D_Reconstruction/
│   ├── utils_dicom.py             # Modular functions (gap check, bit-unpacking, mask alignment)
│   └── run_reconstruction.py      # Main orchestrator script
├── dataset/                       # (Gitignored) Raw 43GB RIDER Lung CT DICOMs
├── processed_data/                # (Gitignored) 344 paired .npy volumes and masks
├── logs/                          # JSON QA logs (gap_log.json)
├── notebooks/
│   └── 01_explore_dicom.ipynb     # Exploratory data analysis and mask overlay visualization
└── README.md
```

## Usage

Run the DICOM ingestion and 3D mask reconstruction pipeline from the project root:

```bash
python 3D_Reconstruction/run_reconstruction.py
```

The script will:
1. Parse the `dataset/rider_lung_ct` folder.
2. Log any spatial gaps to `logs/gap_log.json`.
3. Save paired `(Volume, Mask)` arrays as `.npy` files in `processed_data/`.

### Pipeline Workflow
* **Directory Parsing:** Builds a `(PatientID, StudyUID)` dictionary to pair CT series with their corresponding SEG files.
* **Series Assembly:** Reads CTs, sorts by physical Z-position, and stacks into 3D NumPy arrays `(Z, 512, 512)`.
* **Mask Extraction:** Decodes SEG pixel data, maps frames to Z-coordinates, and builds a 3D binary mask volume.
* **Data Export:** Saves paired `.npy` arrays for fast loading during Deep Learning training.

## Results & QA

During the ingestion of **43 GB** of raw data, the pipeline successfully processed **344 valid CT/Mask pairs**. 

The spatial QA logic detected **34 gap anomalies** (interlaced scanning or missing slices). These are explicitly logged in `logs/gap_log.json` with the exact physical gap size (in mm) to ensure the model does not learn from artificially compressed anatomy.

*(Insert a screenshot of your CT + Mask overlay from the notebook here)*

## Roadmap (Next Steps)

- [x] Raw DICOM ingestion and 1-bit SEG unpacking
- [x] Spatial QA (Gap detection and JSON logging)
- [ ] PyTorch Dataset implementation (2.5D stacking + Lung Windowing)
- [ ] Train 2.5D DeepLabV3+ (ResNet backbone) with Dice + BCE Loss
- [ ] **Domain Shift Experiment:** Train on 1.25mm scans, evaluate on 5mm scans to measure robustness to anisotropic resolution.

## Acknowledgements

* **Dataset:** RIDER Lung CT Collection (The Cancer Imaging Archive). *Zhao, B., Schwartz, L. H., Kris, M. G., & Riely, G. J. (2015). DOI: 10.7937/k9/tcia.2015.u1x8a5nr*
* **Libraries:** `pydicom` for DICOM parsing, `NumPy` for spatial array manipulation.

© 2026 Nida Fareghzadeh
