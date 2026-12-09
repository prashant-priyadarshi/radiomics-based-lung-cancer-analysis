# Project Execution Workflow

## A Novel Framework Towards Reshaping the CNN Topology for Radiomics-Based Lung Cancer CT Image Analysis

This document describes the organization and execution workflow of the research project. It covers dataset preparation, baseline CNN feature extraction, radiomics feature extraction, topology modification experiments, statistical analysis, comparative evaluation, and validation.

The workflow is organized according to the available Python scripts in the repository.

---

# 1. Project Environment Setup

Before executing the scripts:

1. Clone or download the repository.
2. Install the required Python packages using `requirements.txt`.
3. Obtain the NSCLC-Radiomics dataset separately.
4. Arrange the dataset and segmentation masks in the expected local directories.
5. Keep raw medical images, patient-level datasets, and private workbooks outside the public GitHub repository.

Run commands from the repository root directory.

## Expected local data structure

```text
data/
├── NSCLC-Radiomics/
│   └── Patient DICOM folders
├── masks/
│   └── Patient mask files
├── images/
│   └── Converted CT images
└── lung_kaggle/
    ├── images/
    └── masks/
```

The external testing dataset under `lung_kaggle` is separate from the primary NSCLC-Radiomics dataset.

---

# 2. Dataset Preparation and Radiomics Extraction

This stage prepares the medical images and extracts geometric radiomics features.

## Step 2.1: DICOM to NIfTI Conversion

**Script:**

```text
scripts/convert_dicom_to_nifti.py
```

Purpose:
- Read DICOM CT images.
- Convert CT images into NIfTI format.
- Save converted images under `data/images/`.
- Save converted masks under `data/masks/`.

Expected directories:

```text
data/
├── images/
└── masks/
```

**Important:** The conversion script produces NIfTI files with `.nii.gz` extension. Some other scripts currently expect `.nii`. Verify the actual mask filenames and format compatibility before proceeding.

## Step 2.2: Radiomics Feature Extraction

**Script:**

```text
scripts/extract_nsclc_features.py
```

Purpose:
- Read converted CT images and masks.
- Extract radiomics features using PyRadiomics.
- Generate a patient-level feature dataset.

The generated `nsclc_features.csv` contains patient-related information and must remain local.

## Step 2.3: Geometric Mask Feature Extraction

**Script:**

```text
scripts/extract_mask_features.py
```

Features:
- Mask Volume
- Mask Fill Ratio
- Mask Bounding Box Volume

Expected output:

```text
outputs/mask_features.csv
```

This is a patient-level intermediate output and must not be uploaded publicly.

---

# 3. Baseline CNN Feature Extraction

This stage extracts deep features using the baseline CNN architectures.

## Step 3.1: Multi-Model CNN Feature Extraction

**Script:**

```text
scripts/extract_ct_cnn_multi_model.py
```

Architectures:
1. ResNet18
2. VGG16
3. DenseNet121
4. EfficientNet-B0

Configuration:
- Image size: 224 × 224
- Maximum patients: 100
- Selected CT slices: Middle five slices
- Extracted features: Mean, Standard Deviation, Maximum

Expected output files:

```text
outputs/
├── ct_cnn_resnet18.csv
├── ct_cnn_vgg16.csv
├── ct_cnn_densenet121.csv
└── ct_cnn_efficientnet_b0.csv
```

## Step 3.2: MobileNetV2 Feature Extraction

**Script:**

```text
scripts/extract_ct_cnn_mobilenet.py
```

Purpose:
- Extract CNN features using MobileNetV2.
- Generate Mean, Standard Deviation, and Maximum features.

Expected output:

```text
outputs/ct_cnn_mobilenet_v2.csv
```

## Step 3.3: Additional ResNet18 Extraction

**Script:**

```text
scripts/extract_cnn_dicom_features.py
```

Purpose:
- Perform an additional ResNet18-based DICOM feature extraction experiment.

Expected output:

```text
outputs/ct_cnn_resnet.csv
```

This is a separate extraction script. Its output filename is different from the ResNet18 filename expected by the baseline merge script.

---

# 4. Baseline Feature Merging

**Script:**

```text
scripts/merge/merge_resnet.py
```

Purpose:
- Combine extracted CNN features with geometric mask features.
- Merge datasets using patient identifiers.
- Use an inner join to create the final feature datasets.

Expected CNN input filenames:

```text
ct_cnn_resnet18.csv
ct_cnn_vgg16.csv
ct_cnn_densenet121.csv
ct_cnn_efficientnet_b0.csv
ct_cnn_mobilenet_v2.csv
```

Additional input:

```text
outputs/mask_features.csv
```

Expected merged outputs:

```text
outputs/
├── final_features_resnet.csv
├── final_features_vgg.csv
├── final_features_densenet.csv
├── final_features_efficientnet.csv
└── final_features_mobilenet.csv
```

**Dependency warning:** Confirm that all five expected CNN CSV files exist before running the merge script. The additional ResNet extraction script generates `ct_cnn_resnet.csv`, not `ct_cnn_resnet18.csv`. Do not rename or substitute files without verifying their contents and intended experimental relationship.

---

# 5. Baseline Statistical Analysis

After preparing the merged baseline feature datasets, perform statistical analysis.

## Step 5.1: ResNet18 Relationship Analysis

**Script:**

```text
scripts/relation.py
```

Input:

```text
outputs/final_features_resnet.csv
```

Purpose:
- Calculate Spearman correlation.
- Study relationships between CNN features and geometric radiomics features.

## Step 5.2: Multi-Model Relationship Analysis

**Script:**

```text
scripts/all_model_relation.py
```

Inputs:

```text
outputs/final_features_resnet.csv
outputs/final_features_vgg.csv
outputs/final_features_densenet.csv
outputs/final_features_efficientnet.csv
outputs/final_features_mobilenet.csv
```

Purpose:
- Compare correlations across the five CNN architectures.

Expected output:

```text
outputs/correlation_all_models.csv
```

## Step 5.3: Regression Equation Generation

Scripts:

```text
scripts/equation_generation/
├── math_resnet_eqn.py
├── math_vgg_eqn.py
├── math_densenet_eqn.py
├── math_efficientnet_eqn.py
└── math_mobilenet_eqn.py
```

Purpose:
- Perform correlation and regression analysis.
- Generate model-specific equations.
- Evaluate regression relationships.
- Perform additional statistical diagnostics where implemented.

Note: `math_resnet_eqn.py` reads `ct_cnn_multilayer_resnet18.csv` and `mask_features.csv` directly. It should be treated as a separate input workflow rather than assumed to consume `final_features_resnet.csv`.

---

# 6. CNN Topology Modification Experiments

The project includes four topology modification approaches. Each approach has its own feature extraction, merging, and statistical analysis scripts.

## 6.1 Channel Attention

Scripts:

```text
scripts/attention/
├── extract_ct_cnn_attention_features.py
├── merge_attention.py
└── all_models_attention_eqn.py
```

Execution sequence:

1. Extract attention-based CNN features.
2. Merge CNN and mask features.
3. Perform Spearman correlation and regression analysis.
4. Generate equations and analysis outputs.

Expected experiment directory:

```text
outputs/attention/
```

## 6.2 Spatial Pyramid Pooling (SPP)

Scripts:

```text
scripts/spp/
├── extract_ct_cnn_spp_features.py
├── merge_spp.py
└── all_models_spp_eqn.py
```

Execution sequence:

1. Extract SPP-based CNN features.
2. Merge the extracted CNN features with mask features.
3. Perform correlation and regression analysis.
4. Generate model-specific equations.

Expected experiment directory:

```text
outputs/spp/
```

## 6.3 Fully Connected Projection

Scripts:

```text
scripts/fc_projection/
├── extract_ct_cnn_fc_features.py
├── merge_fc.py
└── all_models_fc_eqn.py
```

Execution sequence:

1. Extract CNN features using fully connected projection.
2. Merge projected CNN features with mask features.
3. Perform correlation and regression analysis.
4. Generate model-specific equations.

Expected experiment directory:

```text
outputs/fc_projection/
```

## 6.4 Multilayer Feature Fusion

Scripts:

```text
scripts/multilayer/
├── multilayer_feature_extractor.py
└── equation/
    ├── all_models_multilayer_equation.py
    └── resnet_multilayer_eqn.py
```

Merge script:

```text
scripts/merge/multilayer.py
```

Execution sequence:

1. Extract features from selected CNN layers.
2. Merge multilayer CNN features with mask features.
3. Generate regression equations.
4. Perform statistical analysis and model evaluation.

Expected experiment directory:

```text
outputs/multilayer/
```

The merge script generates `final_features_multilayer_{model}.csv`, which is used by the multilayer equation scripts.

**Methodological note:** The attention and FC projection implementations contain randomly initialized layers without a corresponding training step. Their experimental interpretation should account for this limitation. This documentation does not change their implementation.

---

# 7. Difference Analysis

Scripts:

```text
scripts/difference/
├── resnet_diff.py
├── vgg_difference.py
├── dense_diff.py
├── effiecient_diff.py
└── mobilenet_diff.py
```

Purpose:
- Perform model-specific difference calculations.
- Use geometric mask features and the corresponding implemented equations.

These scripts read:

```text
outputs/mask_features.csv
```

Their individual output filenames are defined inside the scripts.

---

# 8. Comparative Analysis and Journal Tables

**Script:**

```text
scripts/generate_journal_tables.py
```

Purpose:
- Collect results from the topology modification experiments.
- Compare CNN architectures.
- Calculate and summarize performance metrics.
- Generate research comparison tables.

The script reads 20 experiment CSV files from:

```text
outputs/
├── multilayer/
├── spp/
├── fc_projection/
└── attention/
```

The expected input set corresponds to four architectures across five CNN models.

Verify that all expected experiment CSV files are present before execution.

---

# 9. Model Validation

## 9.1 Baseline Model Validation

Scripts:

```text
scripts/validate_all_models.py
scripts/validate_multi_model_patient.py
```

Purpose:
- Validate implemented equations against patient-specific CNN and mask features.
- Calculate predicted values and errors.

## 9.2 Single-Patient Equation Validation

Scripts:

```text
scripts/validate_equation/
├── valid_dense_single_patient.py
├── valid_efficient_single_patient.py
├── valid_mobile_single_patient.py
├── valid_resnet_single_patient.py
└── valid_vgg_single_patient.py
```

Purpose:
- Select a patient.
- Extract CNN features.
- Calculate geometric mask features.
- Apply the corresponding regression equation.
- Calculate prediction error.

## 9.3 External Dataset Testing

Scripts:

```text
scripts/testing/
├── extract_testing_feature_ct.py
├── extract_testing_mask_feature.py
├── test_dense.py
├── test_efficient.py
├── test_mobile.py
├── test_rest.py
└── test_vgg.py
```

Expected external dataset directories:

```text
data/lung_kaggle/
├── images/
└── masks/
```

Execution sequence:

1. Extract CT features.
2. Extract mask features.
3. Run the corresponding model-specific testing scripts.

The testing scripts expect particular input formats and filenames. Verify those before execution.

---

# 10. Tumour Stage Prediction Experiments

Scripts:

```text
scripts/stage_prediction/
├── 1.py
├── stage.py
└── stage_cm.py
```

These scripts implement experimental stage prediction approaches based on:
- Tumour dimensions in centimetres.
- Mask volume thresholds.
- Mask-derived bounding box measurements.

These experiments are separate from the main CNN topology modification workflow.

**Clinical limitation:** The implemented threshold-based rules are experimental and are not equivalent to clinically validated TNM lung cancer staging.

---

# 11. Figure Generation

Scripts:

```text
scripts/img/
├── act_cmp.py
├── avg_err.py
├── comp.py
├── error.py
├── h2.py
├── heatmap.py
├── prediction.py
├── regression.py
└── r_plot.py
```

Purpose:
- CNN activation comparison.
- Error distribution visualization.
- Model comparison.
- Correlation heatmaps.
- Predicted versus actual plots.
- Regression fit plots.
- Residual analysis.

Figures are saved under:

```text
figures/
```

**Input dependency:** Several scripts require local Excel workbooks under `outputs/calculated/`, including `Master.xlsx` and `MasterSheet.xlsx`. These private workbooks are not part of the public repository. The scripts cannot be executed until the required local input files are available.

---

# 12. Repository Outputs

The public repository retains selected aggregate result files:

```text
outputs/
├── model_error_summary.csv
└── resnet18_correlation_summary.csv
```

Figures:

```text
figures/
```

The following must remain excluded from public GitHub uploads:

- Raw DICOM images.
- NIfTI CT images and segmentation masks.
- Patient-level CSV files.
- Patient identifiers and associated metadata.
- Private Excel workbooks.
- Intermediate experiment datasets.
- Model checkpoints and private files.

---

# 13. Recommended High-Level Execution Order

The following is the overall research execution sequence. Individual input/output dependencies should be checked before running each stage.

| Order | Research stage | Main scripts |
|---|---|---|
| 1 | Environment and dataset preparation | Project setup |
| 2 | DICOM conversion, where required | `convert_dicom_to_nifti.py` |
| 3 | Radiomics feature extraction | `extract_nsclc_features.py` |
| 4 | Geometric mask feature extraction | `extract_mask_features.py` |
| 5 | Baseline CNN feature extraction | `extract_ct_cnn_multi_model.py`, `extract_ct_cnn_mobilenet.py` |
| 6 | Baseline feature merging | `merge/merge_resnet.py` |
| 7 | Baseline statistical analysis | `relation.py`, `all_model_relation.py`, `equation_generation/` |
| 8 | Topology modification experiments | `attention/`, `spp/`, `fc_projection/`, `multilayer/` |
| 9 | Difference and comparative analysis | `difference/`, `generate_journal_tables.py` |
| 10 | Model validation | `validate_all_models.py`, `validate_multi_model_patient.py`, `validate_equation/` |
| 11 | External dataset testing | `testing/` |
| 12 | Figure generation | `img/` |
| 13 | Separate stage prediction experiments | `stage_prediction/` |

---

# 14. Important Reproducibility Notes

1. Execute scripts from the repository root directory.
2. Verify the availability of required input datasets before execution.
3. Confirm the actual NIfTI extension (`.nii` or `.nii.gz`) before running mask-dependent scripts.
4. Confirm that CNN extraction filenames match the expected merge input filenames.
5. Check that the required intermediate CSV files exist before statistical analysis.
6. Keep patient-level outputs and private workbooks local.
7. Do not modify the research methodology without documenting and validating the change.
8. Check the generated output files after each experiment.
9. Treat scripts requiring private Excel workbooks as local-only unless their input requirements are separately documented.

**Documentation status:** The workflow has been organized from the current repository scripts and known path configurations. Exact reproducibility still requires verification of dataset formats, file dependencies, and experiment-specific input/output filenames.
