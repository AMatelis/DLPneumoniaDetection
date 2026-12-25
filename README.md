# Pneumonia Detection from Chest X-Ray Images

A biomedical AI research project investigating pneumonia detection in chest X-ray images through a hybrid CNN-Transformer architecture, ensemble learning, explainability, and predictive uncertainty estimation.

The project evaluates deep learning approaches using internal and external validation, with an emphasis on model performance, reliability, interpretability, and generalization across datasets.

![Chest X-ray example](assets/chest-xray-example.png.jpeg)

## Overview

This project investigates binary classification of chest X-ray images into `NORMAL` and `PNEUMONIA` categories using a hybrid deep learning framework combining convolutional neural networks and transformer-based attention.

Key components include:

- **Hybrid CNN-Transformer Architecture:** ResNet50 feature extraction combined with transformer-based attention to capture spatial relationships within chest X-ray images.
- **Ensemble Learning:** Soft-voting ensemble combining ResNet50, EfficientNetB3, and DenseNet121 predictions.
- **Model Evaluation:** Accuracy, sensitivity, specificity, ROC-AUC, F1 score, and Matthews correlation coefficient (MCC).
- **Explainability:** Gradient-weighted Class Activation Mapping (Grad-CAM) to investigate image regions influencing model predictions.
- **Uncertainty Estimation:** Monte Carlo Dropout using 50 stochastic forward passes to estimate predictive uncertainty.
- **Training Optimization:** Transfer learning, two-phase fine-tuning, mixed-precision training, cosine learning-rate scheduling, and focal loss.
- **External Validation:** Evaluation on the RSNA Pneumonia Detection Challenge dataset to investigate generalization beyond the primary dataset.
- **Statistical Analysis:** Bootstrap confidence intervals, paired comparisons, and ablation studies to assess model performance and training contributions.
- **Research Reproducibility:** Modular components for data processing, model training, evaluation, uncertainty analysis, and visualization.

## Visualizations

The following figures present model interpretability, predictive uncertainty, and classification performance from the pneumonia detection research. Visualizations support the analysis of model predictions, evaluation results, and generalization across datasets.

### Grad-CAM Explainability

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to visualize image regions contributing to model predictions. These visualizations help investigate model behavior and interpret predictions from the hybrid CNN-Transformer framework. Highlighted regions are exploratory and do not independently establish clinical validity or confirm that a model relies on medically meaningful features.

![Chest X-ray Grad-CAM Analysis](assets/Chest%20X-ray%20Grad-CAM%20Analysis.png)

### Model Evaluation

Model performance is evaluated using accuracy, sensitivity, specificity, ROC-AUC, F1 score, and Matthews correlation coefficient (MCC). Evaluation visualizations compare the baseline ResNet50 model with the soft-voting ensemble on the internal test set and examine generalization through external validation on the RSNA Pneumonia Detection Challenge dataset.

![Model Evaluation Dashboard](assets/Model%20Evaluation%20Dashboard.png)

### Predictive Uncertainty

Monte Carlo Dropout is used to estimate predictive uncertainty through 50 stochastic forward passes at inference time. The mean prediction and standard deviation are calculated for each sample to examine variation in model outputs and support uncertainty-aware interpretation.

![Predictive Uncertainty Analysis](assets/Predictive%20Uncertainty%20Analysis.png)

### Ensemble Performance and Ablation Analysis

The soft-voting ensemble combines predictions from the hybrid ResNet50 CNN-Transformer, EfficientNetB3, and DenseNet121 architectures. Ablation analysis examines the contribution of data augmentation, cosine learning-rate warmup, ensemble learning, and focal loss to overall model performance.

![Ensemble Performance and Ablation Analysis](assets/Ensemble%20Performance%20and%20Ablation%20Analysis.png)

## Datasets

The project is configured to use two chest X-ray datasets.

### Dataset A: Chest X-Ray

- **Internal name:** `Archive/ChestXRay`
- **Expected location:** `data/archive/chest_xray/`
- **Purpose:** Primary chest X-ray dataset.

### Dataset B: Extra Dataset

- **Internal name:** `ExtraDataset`
- **Expected location:** `data/extra_dataset/`
- **Purpose:** Additional dataset for combined training and dataset-shift experiments.

The original dataset source URLs, exact versions, and licenses still need to be verified against the datasets used. They should be documented before publication or redistribution.

### Class Labels

The data pipeline expects two classes:

- `NORMAL`
- `PNEUMONIA`

### Local Directory Structure

Datasets are stored locally and are excluded from this repository.

```text
data/
├── archive/
│   └── chest_xray/
│       ├── train/
│       │   ├── NORMAL/
│       │   └── PNEUMONIA/
│       ├── val/
│       │   ├── NORMAL/
│       │   └── PNEUMONIA/
│       └── test/
│           ├── NORMAL/
│           └── PNEUMONIA/
└── extra_dataset/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```

Update `configs/default.yaml` if your local dataset paths differ from these defaults.

### Data Processing

The current data pipeline uses TensorFlow/Keras `ImageDataGenerator` to:

- Resize images to 224 × 224 pixels.
- Rescale pixel values by `1/255`.
- Apply training augmentation, including rotation, width and height shifts, shear, zoom, and horizontal flipping.
- Rescale validation images without applying training augmentations.

The baseline pipeline is configured to combine training and validation directories from both datasets. Dataset-shift experiments are intended to investigate performance when training and evaluation data come from different sources.

Before reporting experimental results, verify the dataset provenance, licensing, sample counts, patient-level overlap, and split methodology. Keep final test data separate from training, model selection, threshold optimization, and calibration.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/AMatelis/DLPneumoniaDetection.git
cd DLPneumoniaDetection
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

Alternatively, install the project in editable mode with development dependencies if supported by the current `pyproject.toml` configuration:

```bash
python -m pip install -e ".[dev]"
```

### 3. Verify the environment

Use Python 3.10 or later with a compatible TensorFlow version and the project's required dependencies.

## Usage

The repository includes entry-point scripts for training, evaluation, and figure generation. Confirm that each script is configured for your local datasets before running it.

### Train the model

```bash
python scripts/train.py
```

### Evaluate the model

```bash
python scripts/evaluate.py
```

### Generate research figures

```bash
python scripts/generate_figures.py
```

### Run tests

```bash
python -m pytest -v
```

Training and evaluation require the datasets to be available locally in the expected directory structure.

## Project Structure

```text
DLPneumoniaDetection/
├── assets/
│   ├── chest-xray-example.png.jpeg
│   ├── Chest X-ray Grad-CAM Analysis.png
│   └── Model Evaluation Dashboard.png
├── configs/
│   └── default.yaml
├── data/                     # Local datasets; excluded from Git
├── models/                   # Local model files
├── outputs/                  # Generated results and figures
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── generate_figures.py
├── src/
│   └── pneumonia/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── model.py
│       ├── training.py
│       ├── evaluation.py
│       ├── uncertainty.py
│       ├── explainability.py
│       ├── calibration.py
│       ├── thresholds.py
│       ├── dataset_shift.py
│       ├── visualization.py
│       ├── experiments.py
│       ├── api.py
│       ├── dashboard.py
│       └── cli.py
├── tests/
├── pyproject.toml
├── requirements.txt
├── README.md
└── .gitignore
```

## Research Capabilities

### Model Development and Evaluation

The project uses a pretrained ResNet50 backbone for binary classification and provides tools for training, evaluation, and visualization.

### Explainability

Grad-CAM visualizations can be used to investigate which image regions influence model predictions. These visualizations are exploratory and do not independently establish clinical validity.

### Predictive Uncertainty

Monte Carlo Dropout provides a framework for examining variation in model predictions across stochastic forward passes.

### Probability Calibration and Threshold Selection

Calibration tools assess whether predicted probabilities align with observed outcomes. Threshold-optimization tools support analysis of alternative classification operating points.

Calibration and threshold selection should use appropriate validation data rather than the final test set.

### Dataset Generalization

Dataset-shift experiments are intended to examine how performance changes across data sources. Reliable comparisons require appropriate data separation and consistent evaluation procedures.

## Research Integrity and Limitations

This repository documents a research-oriented software project, not a clinically validated diagnostic system.

- No performance figures should be interpreted as established results unless generated from the documented experimental pipeline.
- Test-set metrics should be reported only after evaluation on appropriately held-out data.
- Dataset sources, licensing, split methodology, and potential data leakage should be verified and documented.
- Grad-CAM visualizations and uncertainty estimates do not independently establish clinical reliability.
- Further validation would be necessary before any clinical application could be considered.

## Contributing

Contributions that improve reliability, reproducibility, and maintainability are welcome.

Potential areas for contribution include:

- Improving training stability and model evaluation.
- Adding explainability and probability-calibration methods.
- Evaluating generalization across datasets.
- Investigating dataset shift and potential data leakage.
- Expanding automated test coverage.
- Improving API, dashboard, and documentation functionality.

Please open an issue to discuss substantial changes before submitting a pull request.

## Support and Discussion

- **Bug reports:** Open a GitHub issue.
- **Feature requests:** Open an issue describing the proposed functionality.
- **Discussion:** Use GitHub Discussions if enabled for the repository.

## Intended Audience

- Students exploring machine learning and biomedical engineering.
- Researchers investigating deep learning for medical imaging.
- Developers studying uncertainty-aware machine learning.
- Contributors interested in reproducible medical AI research.
  
## License

This project’s original code is distributed under the MIT License. See the [LICENSE](LICENSE) file for details. Third-party datasets, images, and dependencies may be subject to separate terms.

## Acknowledgments

I would like to thank Dr. Paul Yi, Associate Member of the Department of Radiology and Section Chief of Intelligent Imaging Informatics at St. Jude Children's Research Hospital, for his feedback on the project's methodology and radiology AI approaches. His guidance helped inform the methodological direction of this project.

## Disclaimer

This project is intended for research and educational purposes only. It is not a validated medical device and must not be used for clinical diagnosis or treatment decisions.
