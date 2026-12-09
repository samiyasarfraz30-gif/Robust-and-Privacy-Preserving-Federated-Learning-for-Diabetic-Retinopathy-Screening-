# Robust and Privacy-Preserving Federated Learning for Diabetic Retinopathy Screening under Non-IID Data

This repository contains the research project **“Robust and Privacy-Preserving Federated Learning for Diabetic Retinopathy Screening under Non-IID Data.”** The study investigates five-grade diabetic retinopathy (DR) classification using federated learning across five public retinal fundus image datasets. It focuses on the challenges of non-IID data, class imbalance, model personalization, and privacy leakage.

> **Research scope:** This project is an experimental research study. Its reported results should not be interpreted as clinical validation or as a ready-to-use medical diagnostic system.

## Table of Contents

- [Overview](#overview)
- [Research Objectives](#research-objectives)
- [Datasets and Federated Clients](#datasets-and-federated-clients)
- [Methodology](#methodology)
- [Algorithms Compared](#algorithms-compared)
- [Privacy Evaluation](#privacy-evaluation)
- [Experimental Setup](#experimental-setup)
- [Reported Results](#reported-results)
- [Limitations](#limitations)
- [Technologies](#technologies)
- [Project Workflow](#project-workflow)
- [Reproducibility Notes](#reproducibility-notes)
- [Citation](#citation)

## Overview

Diabetic retinopathy can lead to vision loss, and screening systems require retinal images from diverse populations and imaging environments. In practice, medical institutions may not be able to pool sensitive patient images because of privacy requirements.

Federated learning (FL) offers an alternative: each client trains locally and shares model updates for aggregation rather than sending its retinal images to a central server. However, FL does not automatically guarantee privacy. It must also address differences between clients' data distributions and the imbalance between DR severity grades.

This study models five naturally separated public datasets as five clients. This preserves real differences in cameras, image quality, populations, and grading practices instead of creating clients by randomly partitioning one dataset.

## Research Objectives

1. Investigate five-grade DR classification under naturally occurring non-IID client data.
2. Compare standard federated learning methods with local-only and centralized training.
3. Examine personalization by keeping selected model components local to each client.
4. Address class imbalance, especially the limited number of severe DR examples.
5. Evaluate the privacy–utility trade-off using differential privacy (DP-SGD).
6. Measure membership leakage in non-private models using a likelihood-ratio membership-inference attack (LiRA).
7. Assess performance on individual clients and on an unseen dataset.

## Datasets and Federated Clients

Each dataset represents one federated client:

| Federated client | Dataset used in the study | Split unit stated in the paper |
|---|---|---|
| Client 1 | APTOS 2019 | Image |
| Client 2 | IDRiD | Image |
| Client 3 | Messidor-2 | Patient (assumed image pairs) |
| Client 4 | DDR | Image |
| Client 5 | EyePACS 2015 | Patient |

The datasets use the five-level International Clinical Diabetic Retinopathy (ICDR) grading scale, from grade 0 to grade 4. Images that could not be graded were excluded.

The paper describes selecting up to 4,000 images per client, stratified by grade where possible. For each of five seeds (0–4), the data were split approximately into 71% training, 14% validation, and 14% testing, subject to the image caps described in the paper.

**Dataset access:** Obtain the datasets from their respective official or authorized public sources and comply with each dataset's access terms, competition rules, and license. This README does not redistribute dataset images.

## Methodology

### Image preprocessing

The research pipeline describes the following preprocessing steps:

- Crop images to the non-black region and apply a circular field-of-view mask.
- Pad images to a square and resize them to **256 × 256** pixels.
- Apply Graham-style local-average enhancement.
- During training, use rotations up to ±20°, brightness and contrast changes up to ±20°, and horizontal and vertical flips.
- Average predictions from an image and its horizontal flip during testing.

### Model architecture

The backbone is an **ImageNet-pretrained ResNet-50** with a five-class classification head. The study uses ordinal decoding for the five DR grades.

### Proposed configuration examined in the paper

The configuration referred to as **“Ours”** combines existing techniques; the paper does not claim it to be a newly invented federated optimization algorithm.

In non-private runs:

- Convolution weights are shared and aggregated.
- Batch-normalization layers and the classification head remain client-local.
- A class-balanced focal loss with an ordinal term is used.

The class-balanced weights are calculated from each client's class counts. The paper specifies effective-number weighting with β = 0.999, focal parameter γ = 2, and ordinal-term coefficient λ = 1.

### Federated training

For the non-private experiments, the paper describes 30 communication rounds, with all five clients participating in each round. Each client performs one local epoch before shared tensors are aggregated using training-set-size weighting.

## Algorithms Compared

The study compares:

- **Central training:** training on pooled data.
- **Local-only training:** one independent model per client.
- **FedAvg:** Federated Averaging.
- **FedProx:** FedAvg with a proximal term.
- **FedBN:** local batch-normalization layers.
- **FedPer:** a client-specific classification head.
- **FedRep:** a shared representation with a client-specific head.
- **Ditto:** personalized federated learning.
- **Ours:** local normalization layers and head in non-private runs, together with class-balanced focal loss and an ordinal term.

## Privacy Evaluation

### Differential privacy

The paper evaluates DP-SGD using Opacus and a Rényi privacy accountant. The target privacy budgets are:

`ε ∈ {1, 2, 4, 8, 16}`

with `δ = 10⁻⁵`, as well as a no-noise reference. The private experiments use a reduced training schedule of 15 rounds and are reported using three seeds (with only two completed seeds for the Ours configuration at ε = 16, as stated in the paper).

In private runs, the trainable components are restricted. The paper describes client-local scale-and-shift normalization parameters and a shared classification head for the Ours configuration.

### Membership-inference audit

LiRA is used to measure whether an attacker can infer if an image was included in model training. The audit is performed on **non-private** FedAvg, FedBN, and Ours models. It considers both the aggregated/global view and each client's own personalized model.

The paper does **not** report membership-inference attacks against DP models or gradient-inversion attacks.

> Federated learning alone is not a formal privacy guarantee. The study evaluates specific privacy mechanisms and attacks; its attack results are empirical measurements, not proof that a model is immune to privacy attacks.

## Experimental Setup

The paper reports the following main settings:

| Setting | Value / description |
|---|---|
| Backbone | ImageNet-pretrained ResNet-50 |
| DR classes | 5 (ICDR grades 0–4) |
| Input resolution | 256 × 256 |
| Number of clients | 5 |
| Non-private communication rounds | 30 |
| Private communication rounds | 15 |
| Non-private seeds | 5 (0–4) |
| Private seeds | 3, with the ε = 16 Ours result based on 2 completed seeds |
| Non-private local training | 1 local epoch per round |
| Non-private batch size | 32 |
| Non-private optimizer | SGD; momentum 0.9; weight decay 10⁻⁴ |
| Main evaluation metric | Quadratic Weighted Kappa (QWK) |
| Additional evaluation | Per-grade recall, worst-client performance, leave-one-dataset-out evaluation, and membership-inference metrics |
| Reported hardware | One NVIDIA T4 GPU |

## Reported Results

The following values are taken from the research paper. Non-private QWK values below are means ± standard deviations across five seeds, using validation-calibrated thresholds.

### Non-private test performance

| Method | Mean QWK | Worst-client QWK |
|---|---:|---:|
| Central training | 0.798 ± 0.008 | 0.614 ± 0.041 |
| Local-only | 0.781 ± 0.013 | 0.553 ± 0.027 |
| FedAvg | 0.772 ± 0.016 | 0.567 ± 0.060 |
| FedProx | 0.778 ± 0.023 | 0.573 ± 0.074 |
| FedBN | 0.792 ± 0.024 | 0.603 ± 0.049 |
| FedPer | 0.766 ± 0.006 | 0.498 ± 0.048 |
| FedRep | 0.767 ± 0.009 | 0.506 ± 0.047 |
| Ditto | 0.789 ± 0.023 | 0.586 ± 0.056 |
| Ours | 0.785 ± 0.025 | 0.549 ± 0.074 |

The paper reports that the examined configuration did **not** establish a statistically reliable overall agreement improvement over FedAvg after accounting for seed variation. Central training and FedBN achieved higher mean QWK in the reported table.

### Privacy-related findings

- At **ε = 2**, the paper reports mean QWK of **0.172 ± 0.036** for Ours and **−0.009 ± 0.016** for FedAvg in the private experiments.
- The aggregated Ours model had a lower LiRA attack AUC than FedAvg in the reported comparison: **0.588 versus 0.652**.
- These privacy-related benefits came with trade-offs, including lower performance on EyePACS and held-out clients. The paper also reports greater attack vulnerability for customized client models at a very low false-positive rate.

Interpret these results in the context of the paper's experimental limitations and seed counts; they should not be generalized beyond the evaluated setup.

## Limitations

The research paper identifies important limitations:

- APTOS, IDRiD, and DDR were split at image level because patient identifiers were unavailable; this can allow images from the same patient to appear across splits.
- Messidor-2 patient pairing was assumed from sequential filenames and was not verified against dataset documentation.
- EyePACS is the only client described as having complete patient-level separation.
- Secure aggregation is included in the proposed architecture conceptually but was **not simulated**; the server averaged plain updates.
- The class counts used for class-balanced weights were not privatized.
- Membership-inference attacks were conducted only on non-private models.
- Gradient-inversion attacks were not evaluated.
- Private results use fewer seeds than non-private results, and the Ours result at ε = 16 uses two completed seeds.
- The customized configuration performed less well on EyePACS and unseen clients in important evaluations.

These limitations should be considered before interpreting the results or applying the approach in a real clinical environment.

## Technologies

The research paper identifies these main tools and technologies:

- **Python**
- **PyTorch**
- **Torchvision**
- **Opacus** (differentially private training)
- **scikit-learn**
- **Kaggle datasets and notebook environment**
- **NVIDIA T4 GPU** (reported experimental hardware)

Exact package versions and a complete environment lockfile are not specified in the paper. Add a `requirements.txt` with the versions used by your implementation if you want others to reproduce your exact code environment.

## Project Workflow

The research pipeline can be summarized as:

1. Acquire the five public DR datasets and check their access conditions.
2. Map each dataset to one federated client.
3. Clean, grade-filter, preprocess, and split the images.
4. Initialize the ImageNet-pretrained ResNet-50 model.
5. Train and compare local, centralized, and federated baselines.
6. Train the personalized configuration.
7. Run DP-SGD experiments at the specified privacy budgets.
8. Evaluate QWK, per-grade recall, worst-client results, and held-out-client generalization.
9. Run LiRA membership-inference audits on the specified non-private models.
10. Summarize performance, privacy, and generalization trade-offs.

## Reproducibility Notes

This README documents the experimental design and findings described in the research paper. It does not assume a particular source-code folder structure or provide unverified commands.

To reproduce the experiments, make sure your implementation matches the paper's:

- Dataset versions and client mapping.
- Patient/image split rules and random seeds.
- Preprocessing and image resolution.
- Model configuration and loss functions.
- Federated algorithms and aggregation settings.
- DP-SGD accountant, privacy parameters, and training schedule.
- Evaluation and membership-inference protocols.

For exact execution instructions, add the notebook or script names, dataset input paths, dependency versions, and commands that correspond to the code actually included in this repository.

## Citation

If you use or refer to this work, cite the research paper:

**“Robust and Privacy-Preserving Federated Learning for Diabetic Retinopathy Screening under Non-IID Data.”**  
Authors listed in the uploaded manuscript: Dr. Muhammad Adeel Abid, Samiya Sarfraz, and Amna Maqsood.

The manuscript currently contains placeholder publication metadata (including publication date and DOI details). Replace this citation with the final, verified bibliographic information if the paper is formally published.

---

**Disclaimer:** This repository is for research and educational purposes. It is not a substitute for professional medical advice, diagnosis, or treatment.
