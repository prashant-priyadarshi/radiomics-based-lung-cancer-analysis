# A Novel Framework Towards Reshaping the CNN Topology for Radiomics-Based Lung Cancer CT Image Analysis

A research project exploring the relationship between deep CNN features and geometric radiomics characteristics of lung tumours using CT images from the NSCLC-Radiomics dataset.

## Overview

This project investigates CNN-based feature extraction and topology modification techniques for radiomics-based lung CT image analysis. It combines deep features extracted from convolutional neural networks with geometric tumour characteristics to study their statistical relationships.

The research also explores different CNN topology modification strategies and evaluates their influence on extracted feature representations.

## Research Objectives

- Develop a pipeline for processing lung CT images and tumour masks.
- Extract geometric radiomics features from tumour segmentation masks.
- Extract deep features using multiple CNN architectures.
- Investigate CNN topology modification techniques.
- Analyse relationships between CNN features and geometric radiomics features using statistical methods.

## Research Workflow

The overall research methodology consists of CT image preprocessing, CNN feature extraction, geometric radiomics feature extraction, feature integration, statistical analysis, regression modelling, and validation.

![Research Workflow](./figures/FlowChart.png)

## Dataset

**Dataset:** NSCLC-Radiomics

The experiments use CT images and corresponding tumour segmentation masks.

The final merged feature datasets used in the reported experiments contain 99 records.

> The original dataset is not included in this repository. Users must obtain it from its authorised source and comply with its access and usage conditions.

## CNN Architectures

Five CNN architectures are investigated:

1. ResNet18
2. VGG16
3. DenseNet121
4. EfficientNet-B0
5. MobileNet-V2

Three CNN feature statistics are considered:

- Mean
- Standard Deviation (Std)
- Maximum (Max)

## Geometric Radiomics Features

The study considers three geometric tumour characteristics:

- Mask Volume
- Mask Fill Ratio
- Mask Bounding Box Volume

These features are used to investigate relationships between tumour geometry and CNN-derived feature representations.

## Proposed CNN-Based Feature Extraction Framework

The proposed framework extracts statistical features (Mean, Standard Deviation, and Maximum) from five pre-trained CNN architectures after image preprocessing and global average pooling.

![Proposed CNN-Based Feature Extraction Framework](https://raw.githubusercontent.com/prashant-priyadarshi/radiomics-based-lung-cancer-analysis/main/figures/Common_Arch.png)

## CNN Topology Modification Techniques

The framework investigates four topology modification approaches:

### 1. Channel Attention

Explores channel-wise feature recalibration to investigate the importance of different feature channels.

### 2. Fully Connected Projection

Investigates a fully connected projection-based approach for transforming CNN feature representations.

### 3. Multilayer Feature Fusion

Explores feature integration across multiple network layers.

### 4. Spatial Pyramid Pooling (SPP)

Investigates spatial pyramid pooling for representing features at multiple spatial scales.

## Statistical Analysis

The project includes:

- Spearman correlation analysis
- Multiple Linear Regression
- Prediction error analysis
- Actual-versus-predicted comparisons
- Residual and error visualisation

## Repository Structure

```text
radiomics-based-lung-cancer-analysis/
│
├── scripts/
│   ├── attention/
│   ├── difference/
│   ├── equation_generation/
│   ├── fc_projection/
│   ├── img/
│   ├── merge/
│   ├── multilayer/
│   ├── spp/
│   ├── stage_prediction/
│   ├── testing/
│   └── validate_equation/
│
├── figures/
│
├── outputs/
│   ├── model_error_summary.csv
│   └── resnet18_correlation_summary.csv
│
├── data/
│
├── docs/
│   └── PROJECT_WORKFLOW.md
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Experimental Results

### Model-wise Prediction Error

The following values are extracted from the project's `MasterSheet.xlsx` error table.

| CNN Architecture | Minimum Error | Maximum Error | Average Error |
|---|---:|---:|---:|
| ResNet18 | 0.000474 | 0.148213 | 0.036304 |
| VGG16 | 0.000221 | 0.035855 | 0.011426 |
| DenseNet121 | 0.000358 | 0.060253 | 0.016562 |
| EfficientNet-B0 | 0.000032 | 0.064697 | 0.020160 |
| MobileNetV2 | 0.000249 | 0.025973 | 0.007986 |

MobileNetV2 has the lowest average error in this reported comparison.

### ResNet18 Correlation Analysis

The following correlations are extracted from the implementation's correlation workbook.

| CNN Feature | Radiomics Feature | Correlation | P-value |
|---|---|---:|---:|
| Mean | Mask Volume | -0.149239 | 0.140394 |
| Mean | Mask Fill Ratio | -0.166333 | 0.099876 |
| Mean | Mask BBox Volume | -0.216425 | 0.031427 |
| Std | Mask Volume | -0.355498 | 0.000305 |
| Std | Mask Fill Ratio | -0.345850 | 0.000454 |
| Std | Mask BBox Volume | -0.293024 | 0.003246 |
| Max | Mask Volume | -0.307582 | 0.001955 |
| Max | Mask Fill Ratio | -0.309573 | 0.001820 |
| Max | Mask BBox Volume | -0.369215 | 0.000169 |

These results indicate negative correlations between the examined ResNet18 feature statistics and geometric radiomics features.

At the 0.05 significance level, all reported Std and Max correlations are statistically significant. Among the Mean correlations, only the relationship with Mask Bounding Box Volume is statistically significant.

## Research Figures

The `figures/` directory contains research visualisations, including:

- CNN architecture diagrams
- Research workflow and pipeline diagrams
- Feature comparison and heatmaps
- Prediction-versus-actual plots
- Regression and residual plots
- Error distribution and histograms

## Installation

Python 3.x is required.

### 1. Clone the repository

```bash
git clone https://github.com/prashant-priyadarshi/radiomics-based-lung-cancer-analysis.git

cd radiomics-based-lung-cancer-analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment on Windows

```cmd
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

The required dependencies are listed in `requirements.txt`.

## Usage

The project scripts are organized into separate stages covering:

- Dataset preparation
- CNN feature extraction
- Radiomics feature extraction
- Feature merging
- CNN topology modification
- Statistical analysis
- Equation generation
- Model validation
- External dataset testing
- Research visualisation

Before running the scripts:

1. Obtain the NSCLC-Radiomics dataset separately.
2. Arrange the DICOM images and segmentation masks in the expected local directories.
3. Install the required Python dependencies.
4. Verify the input file formats and output directory structure.
5. Review the required input files for each experiment.

The project contains separate workflows for baseline CNN feature extraction and radiomics feature extraction.

**For detailed execution instructions, script dependencies, expected inputs, outputs, and the recommended execution sequence, refer to:**

[Project Execution Workflow](docs/PROJECT_WORKFLOW.md)

Some experiments require intermediate CSV files or locally available Excel workbooks that are not included in this public repository.

Raw medical images, patient-level datasets, and private research workbooks are not distributed with this repository.

## Publications

### 1. Comparative Analysis of CNN Feature Extraction Architectures and Their Relationship with Lung Tumour Geometric Radiomics

- Journal: International Journal of Engineering Research & Technology (IJERT)
- Volume: 15
- Issue: 11
- Year: 2026
- Paper ID: IJERTV15IS111657

[Read the published paper](https://www.ijert.org/comparative-analysis-of-cnn-feature-extraction-architectures-and-their-relationship-with-lung-tumour-geometric-radiomics-ijertv15is111657)

### 2. Comparative Study on the Performance of Variants for Singular Value Decomposition Based-Image Compression

- Journal: International Journal of Engineering Research & Technology (IJERT)
- Volume: 15
- Issue: 11
- Year: 2026
- Paper ID: IJERTV15IS111080

[Read the published paper](https://www.ijert.org/comparative-study-on-the-performance-of-variants-for-singular-value-decomposition-based-image-compression-ijertv15is111080)

## Conference Presentation

**Conference:** ICIDTSM 2026

**Venue:** IIT Madras, Chennai, India

**Dates:** 20–22 July 2026

**Paper ID:** 2703

**Research Title:** A Novel Framework Towards Reshaping the CNN Topology for Radiomics-Based Lung Cancer CT Image Analysis.

## Research Interests

- Artificial Intelligence
- Machine Learning
- Deep Learning
- Medical Image Analysis
- Radiomics
- Convolutional Neural Networks
- Computer Vision

## Author

**Prashant Priyadarshi**

Assistant Professor | AI & ML Researcher

GitHub: [prashant-priyadarshi](https://github.com/prashant-priyadarshi)

LinkedIn: [Connect on LinkedIn](https://www.linkedin.com/in/prashant-priyadarshi-98a200194/)

## Disclaimer

This repository is intended for academic and research purposes. The reported experimental results are specific to the implementation and dataset used in this study. They should not be interpreted as clinical validation or a medical diagnostic system.

Dataset users are responsible for following the original dataset's licence, access restrictions, and applicable privacy requirements.
