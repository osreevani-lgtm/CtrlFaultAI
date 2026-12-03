[![DOI](https://zenodo.org/badge/github/1481798684.svg)](https://doi.org/10.5281/zenodo.24775825)
# CtrlFaultAI
### An AI-Enabled Framework for Intelligent Fault Detection and Classification in Electric Controllers

## Overview

CtrlFaultAI is an intelligent fault detection and classification framework designed for electric controllers. It integrates advanced signal processing, deep learning, attention mechanisms, and optimization techniques to improve fault identification and monitoring.

The framework combines a CNN–BiLSTM–Attention architecture (XLightDetect) with Improved Grey Wolf Optimization (IGWO) for latency-aware hyperparameter optimization.

## Key Features

- Intelligent fault detection and classification
- CNN–BiLSTM–Attention-based XLightDetect architecture
- Improved Grey Wolf Optimization (IGWO)
- Advanced signal processing and feature extraction
- Voltage, current, vibration, and temperature analysis
- Interpretable model predictions using attention mechanisms
- Multi-class fault classification
- Model performance evaluation and visualization
- Edge deployment support through ONNX
- Real-time monitoring workflow and predictive maintenance support

## System Architecture

The CtrlFaultAI framework consists of the following major components:

1. Data Acquisition and Preprocessing
2. Signal Processing and Feature Extraction
3. XLightDetect Deep Learning Architecture
4. Improved Grey Wolf Optimization
5. Fault Detection and Classification
6. Model Evaluation and Explainability
7. Edge Deployment and Monitoring

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
- ONNX
- PyYAML

## Model Architecture

**XLightDetect**

The proposed deep learning architecture integrates:

- Convolutional Neural Network (CNN)
- Bidirectional Long Short-Term Memory (BiLSTM)
- Additive Attention Mechanism
- Dense Classification Layer

**Optimization Algorithm**

Improved Grey Wolf Optimization (IGWO) is used for hyperparameter optimization through logistic initialization, leader updates, and chaotic perturbation.

## Fault Categories

The framework supports the following fault categories:

- Normal
- Short Circuit
- Open Circuit
- Mechanical Fault
- Thermal Fault
- Mixed Fault

## Dataset Preparation

The framework accepts structured CSV recordings containing a consistent subset of the following features:

- Voltage
- Current
- Vibration
- Temperature

Each recording should represent an independent machine or session.

Prepare a CSV manifest with the following columns:

```csv
path,group,label,fs,condition
recordings/run001.csv,machine01_session01,normal,12000,load1
recordings/run002.csv,machine02_session01,mechanical,12000,load2
```

Ensure consistent channel ordering, comparable measurement units, and appropriate sampling rates across recordings.

## Installation

**Requirements**

- Python 3.10–3.12
- PyTorch-compatible environment
- Git

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/CtrlFaultAI.git
cd CtrlFaultAI
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Execution

Run the unit tests:

```bash
python -m pytest -q
```

Run the main pipeline:

```bash
python run_pipeline.py --profile colab --dataset motor_ac --manifest data/ac/manifest.csv
```

Run the optimization and evaluation suite:

```bash
python run_pipeline.py --profile colab --dataset motor_ac --manifest data/ac/manifest.csv --suite
```

## Edge Deployment

Install edge dependencies:

```bash
pip install -r requirements-edge.txt
```

Export the trained model:

```bash
python deploy.py export --run outputs/42
```

Run model benchmarking:

```bash
python deploy.py benchmark --run outputs/42 --runtime onnx
```

Run monitoring workflow:

```bash
python deploy.py stream --run outputs/42 --manifest data/ac/manifest.csv
```

## Performance Evaluation

The framework supports the following evaluation outputs:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix
- ROC Curves
- Precision–Recall Curves
- Learning Curves
- Model Inference Time
- Optimization Performance

## Project Structure

```text
CtrlFaultAI/
│
├── ctrlfaultai/
│   ├── train.py
│   ├── data.py
│   ├── igwo.py
│   ├── model.py
│   ├── plots.py
│
├── configs/
│   ├── smoke.yaml
│   ├── colab.yaml
│   └── research.yaml
│
├── tests/
│   └── test_core.py
│
├── verification/
│
├── requirements.txt
├── requirements-edge.txt
├── run_pipeline.py
├── deploy.py
├── thermal_only.py
├── pytest.ini
├── .gitignore
└── README.md
```

## Output and Visualization

The framework generates:

- Trained model checkpoints
- Feature scaling information
- Training and validation learning curves
- Fault classification predictions
- Attention visualizations
- Confusion matrices
- ROC and Precision–Recall curves
- Runtime performance reports
- Evaluation metrics in CSV format
- High-resolution plots in PNG and PDF formats

## Testing and Deployment Notes

The repository includes core unit tests and execution utilities. ONNX export and physical edge hardware deployment require additional environment-specific verification. The monitoring workflow supports offline data replay and advisory events.
