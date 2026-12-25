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

The following figures summarize model interpretability, performance evaluation, predictive uncertainty estimation, and ensemble learning in the pneumonia classification study. They illustrate the model's methodology and reported results, including internal test performance, external validation, and ablation analysis.

### Grad-CAM Explainability

Gradient-weighted Class Activation Mapping (Grad-CAM) provides a visual representation of image regions associated with the hybrid CNN-Transformer model's predictions. This visualization illustrates the approach used to examine model behavior and interpret predictions. Highlighted regions are exploratory and do not independently establish clinical validity or confirm medically meaningful feature reliance.

![Grad-CAM Pneumonia Classification Overview](assets/Grad-CAM%20Pneumonia%20Classification%20Overview.png)

### Model Evaluation

Model performance is evaluated using accuracy, sensitivity, specificity, ROC-AUC, F1 score, and Matthews correlation coefficient (MCC). The figure compares the baseline ResNet50 model with the soft-voting ensemble on the internal test set and summarizes external validation results on the RSNA Pneumonia Detection Challenge dataset.

![Pneumonia Model Performance Comparison](assets/comparative_pneumonia_model_performance_clean.png)

### Predictive Uncertainty

Monte Carlo Dropout is used to estimate predictive uncertainty through 50 stochastic forward passes at inference time. The mean prediction and standard deviation are calculated for each sample to characterize variation in model outputs. The figure illustrates this uncertainty estimation workflow and the interpretation of repeated predictions.

![Monte Carlo Dropout Uncertainty Workflow](assets/Monte%20Carlo%20Dropout%20Uncertainty%20Workflow.png)

### Ensemble Learning and Ablation Analysis

The soft-voting ensemble combines prediction probabilities from the hybrid ResNet50 CNN-Transformer, EfficientNetB3, and DenseNet121 architectures. Ablation analysis examines the contribution of ensemble learning, data augmentation, focal loss, and cosine learning-rate warmup through their reported reductions in classification accuracy.

![Pneumonia Classification Ensemble Analysis](assets/Pneumonia%20Classification%20Ensemble%20Analysis.png)

## Datasets

The study uses two publicly available chest X-ray datasets for model development, internal evaluation, and external validation.

### Dataset A: NIH ChestX-ray14

- **Dataset:** NIH ChestX-ray14
- **Images:** 112,120 frontal chest X-rays from 30,805 patients
- **Labels:** 14 thoracic conditions
- **Purpose:** Model development and internal evaluation

ChestX-ray14 includes labels for Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural Thickening, and Hernia.

For this study, the primary classification task focused on pneumonia detection. The selected dataset subset included 5,856 pneumonia-positive images and 20,000 randomly sampled pneumonia-negative images.

Data were partitioned at the patient level into training (70%), validation (10%), and internal test (20%) sets to reduce the risk of patient overlap across splits.

### Dataset B: RSNA Pneumonia Detection Challenge

- **Dataset:** RSNA Pneumonia Detection Challenge
- **Images:** 26,684 chest X-rays with expert-radiologist annotations
- **Purpose:** Independent external validation

The RSNA dataset was reserved exclusively for external testing. No RSNA images were used during model training or hyperparameter tuning. This independent evaluation was used to assess generalization beyond the primary dataset.

### Class Labels

The study's primary classification task uses two categories:

- `PNEUMONIA`
- `NORMAL`

These binary labels represent the pneumonia detection task and are distinct from the 14 thoracic condition labels available in the original NIH ChestX-ray14 dataset.

### Local Directory Structure

Datasets are stored locally and excluded from this repository. The following directory layout represents the expected structure for the repository's data-loading pipeline.

The folder organization used by the local scripts is separate from the patient-level dataset partitioning described in the research manuscript.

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

## Data Processing

Chest X-ray images were resized to 224 × 224 pixels and normalized using ImageNet statistics.

Training-time data augmentation was performed using the Albumentations library to improve model robustness. Augmentation techniques included:

- Contrast Limited Adaptive Histogram Equalization (CLAHE).
- Random brightness and contrast adjustments.
- Gaussian noise.
- Elastic transformations.
- Grid distortion.

Augmentation was applied only during training and disabled during validation and testing.

The NIH ChestX-ray14 dataset was partitioned at the patient level into training (70%), validation (10%), and internal test (20%) sets. The RSNA Pneumonia Detection Challenge dataset was reserved exclusively for external validation and was not used for training or hyperparameter tuning.

The experimental preprocessing and dataset partitioning described here correspond to the research manuscript. Reproducing these procedures requires the appropriate dataset configuration and implementation in the training pipeline.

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
│   ├── Grad-CAM Pneumonia Classification Overview.png
│   ├── Monte Carlo Dropout Uncertainty Workflow.png
│   ├── Pneumonia Classification Ensemble Analysis.png
│   └── comparative_pneumonia_model_performance_clean.pdf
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
```text
## Research Capabilities

### Hybrid CNN-Transformer Architecture

The primary model combines an ImageNet-pretrained ResNet50 convolutional neural network with a lightweight Transformer encoder to extract local visual features and model long-range spatial relationships within chest X-ray images. A fully connected classification head produces pneumonia prediction probabilities for binary classification.

### Ensemble Learning

The project evaluates a soft-voting ensemble combining three independently trained architectures:

- **Hybrid ResNet50 CNN-Transformer:** Combines convolutional feature extraction with Transformer-based spatial modeling.
- **EfficientNetB3:** Provides an alternative convolutional architecture for image classification.
- **DenseNet121:** Uses densely connected convolutional layers to support feature reuse and representation learning.

The ensemble averages prediction probabilities across the three models to produce a combined classification output.

### Explainability

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to visualize image regions associated with model predictions. These heatmaps provide an exploratory approach to examining model behavior and interpreting classification outputs. They do not independently establish clinical validity or confirm medically meaningful feature reliance.

### Predictive Uncertainty

Monte Carlo Dropout is used to estimate predictive uncertainty through 50 stochastic forward passes at inference time. The mean prediction and standard deviation are calculated to characterize variation in model outputs and provide additional context beyond a single prediction probability.

### Model Evaluation and Statistical Analysis

Model performance is assessed using:

- Accuracy
- Sensitivity
- Specificity
- ROC-AUC
- F1 score
- Matthews correlation coefficient (MCC)

Statistical evaluation includes 95% bootstrap confidence intervals based on 1,000 iterations and paired bootstrap hypothesis testing to compare model performance.

### External Validation and Generalization

The NIH ChestX-ray14 dataset is used for model development and internal evaluation, with patient-level training, validation, and test partitions.

The RSNA Pneumonia Detection Challenge dataset is reserved for independent external testing and is not used during training or hyperparameter tuning. This evaluation examines generalization to a separate data source and highlights potential limitations in cross-dataset performance.

### Ablation Analysis

Ablation experiments examine the contribution of individual training and modeling components by evaluating performance changes when selected components are removed. These experiments assess the effects of:

- Data augmentation
- Cosine learning-rate scheduling with warmup
- Focal loss
- Ensemble learning

## Research Integrity and Limitations

This repository documents a research-oriented pneumonia classification project and is not a clinically validated diagnostic system.

- Reported performance metrics represent experimental results described in the research manuscript and should not be interpreted as evidence of clinical readiness.
- Internal test performance and external validation results are reported separately to distinguish evaluation within the primary dataset from generalization to an independent data source.
- Patient-level partitioning is used for the primary dataset to reduce the risk of patient overlap across training, validation, and test sets.
- Grad-CAM visualizations indicate image regions associated with model predictions but do not establish causal reasoning or medically meaningful feature reliance.
- Monte Carlo Dropout provides an estimate of prediction variability but does not guarantee that uncertainty estimates are clinically reliable or fully capture model uncertainty.
- External validation demonstrates the importance of evaluating performance across different datasets and highlights potential limitations in generalization.
- Further evaluation using diverse, multi-center clinical datasets, prospective testing, and appropriate clinical oversight would be necessary before considering real-world diagnostic applications.

## Contributing

Contributions that improve reproducibility, model evaluation, and maintainability are welcome.

Potential areas for contribution include:

- Improving CNN-Transformer and ensemble evaluation.
- Extending uncertainty estimation and explainability methods.
- Investigating cross-dataset generalization and dataset shift.
- Improving statistical analysis and reproducibility.
- Expanding automated testing and documentation.

Please open a GitHub issue to discuss substantial changes before submitting a pull request.

## Support and Discussion

- **Bug reports:** Open a GitHub issue.
- **Feature requests:** Open an issue describing the proposed improvement.
- **Research discussion:** Use GitHub Discussions if enabled for the repository.

## Intended Audience

- Students exploring machine learning and biomedical engineering.
- Researchers studying deep learning for medical imaging.
- Developers interested in explainable and uncertainty-aware AI.
- Individuals exploring reproducible medical AI research and evaluation.

## License

This project's original code is distributed under the MIT License. See the [LICENSE](LICENSE) file for details.

Third-party datasets, images, and dependencies may be subject to separate licensing and usage terms.

## Acknowledgments

I would like to thank Dr. Paul Yi, Associate Member of the Department of Radiology and Section Chief of Intelligent Imaging Informatics at St. Jude Children's Research Hospital, for his feedback on the project's methodology and medical imaging AI approaches. His guidance helped inform the direction of this research.

I also dedicate this project to my grandmother, whose experience with pneumonia inspired my interest in developing AI approaches for medical imaging and disease detection.

## Disclaimer

This project is intended for research and educational purposes only. It is not a clinically validated medical device and must not be used for medical diagnosis, treatment decisions, or patient care.
