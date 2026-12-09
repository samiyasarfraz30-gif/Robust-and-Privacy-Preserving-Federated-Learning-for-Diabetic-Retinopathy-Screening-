# Federated Learning for Diabetic Retinopathy – Version 4

## Overview

This directory contains the earlier experimental implementation (Version 4) of our research project on federated learning for diabetic retinopathy screening.

The Version 4 framework investigates federated learning performance across multiple retinal fundus datasets, including comparisons of federated algorithms, cross-dataset evaluation, ablation studies, and privacy analysis.

These notebooks are retained as an earlier experimental version for research reference and comparison with Version 5.

## Experimental Notebooks

| Notebook | Description |
|---|---|
| `dr-experiments-01.ipynb` | Main comparison of centralized, local, and federated learning methods across three random seeds. |
| `dr-experiments-02.ipynb` | Leave-One-Dataset-Out evaluation and ablation experiments. |
| `dr-experiments-03.ipynb` | Differential Privacy tuning, LiRA membership inference, and final report generation. |

## Datasets

The experiments use five retinal fundus image datasets:

- APTOS 2019
- IDRiD
- Messidor-2
- DDR
- EyePACS

These datasets represent separate clients/sites in the federated learning framework.

**Note:** The datasets are not included in this repository and must be obtained separately according to their respective usage conditions.

## Federated Learning Methods

The experimental comparison includes:

- FedAvg
- FedProx
- FedBN
- FedPer
- FedRep
- Ditto
- Proposed personalized federated learning method

The proposed method uses local normalization layers and a local classification head, together with class-balanced focal loss and an ordinal loss component.

## Experimental Components

### 1. Main Federated Learning Comparison

The first notebook evaluates centralized, local, and federated learning approaches using three random seeds.

### 2. Cross-Dataset Evaluation

The second notebook performs Leave-One-Dataset-Out evaluation to investigate generalization across different datasets/sites.

### 3. Ablation Studies

Ablation experiments investigate the contribution of different components of the proposed federated learning framework.

### 4. Differential Privacy

The third notebook investigates Differential Privacy using DP-SGD, including privacy parameter tuning and evaluation at different privacy budgets.

### 5. Membership Inference Analysis

LiRA (Likelihood Ratio Attack) is used to investigate membership inference risks under global and client-specific model views.

## Evaluation and Statistical Analysis

The framework includes:

- Quadratic Weighted Kappa (QWK).
- Classification evaluation metrics.
- Mean and standard deviation across seeds.
- Bootstrap confidence intervals.
- Paired statistical tests.
- Holm correction for multiple comparisons.
- Membership inference AUC and true positive rates.

## Execution Environment

The experiments are designed for Kaggle Notebooks.

- Programming Language: Python
- Deep Learning Framework: PyTorch
- Accelerator: NVIDIA T4 GPU
- Image Processing: OpenCV
- Numerical Computing: NumPy
- Data Analysis: Pandas
- Machine Learning Utilities: Scikit-learn
- Differential Privacy: Opacus
- Statistical Analysis: SciPy

## Execution Instructions

The three notebooks follow a sequential execution workflow:

1. Execute `dr-experiments-01.ipynb` for the main comparison.
2. Attach the output of Notebook 1 and execute `dr-experiments-02.ipynb`.
3. Attach the output of Notebook 2 and execute `dr-experiments-03.ipynb`.
4. Follow the notebook instructions for resuming incomplete runs and generating the final report.

Use the Kaggle GPU accelerator and enable Internet as specified in the notebooks.

## Results

The experimental workflow is configured to save reports, CSV files, and evaluation tables.

Actual results should be interpreted using the generated reports and verified notebook outputs.

## Relationship to Version 5

Version 4 represents the earlier experimental implementation. The updated Version 5 experiments are available in the `v5` directory of the parent `notebooks` folder.

## Research Purpose

This implementation provides an earlier experimental baseline for investigating federated learning performance, generalization, and privacy considerations in diabetic retinopathy screening.
