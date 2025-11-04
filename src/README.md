# Propensity Models Training Pipeline

ML training pipeline for customer propensity models, deployed on Google Cloud Vertex AI.

## Overview

This package trains XGBoost classifiers to predict customer behavior across multiple segments. It includes:

- **Modern Python 3.8+ codebase** with type hints
- **Centralized configuration** for easy maintenance
- **Comprehensive error handling** and logging
- **Support for hyperparameter tuning** via Vertex AI
- **Model calibration** for improved probability estimates
- **Automated artifact management** on Google Cloud Storage

---

## Quick Start

### Installation

Build the package from the `src` directory:

```bash
cd src
python setup.py sdist bdist_wheel
```

This creates a wheel file in `src/dist/` that can be deployed to Vertex AI.

### Basic Usage

Train a propensity model for a specific segment:

```bash
python -m proptrainer.train \
  --segment=104 \
  --model_dir=gs://your-bucket/models/segment-104
```

**Required Arguments:**
- `--segment`: Customer segment ID (104, 106, 108, 109, 110, 112, 114, 115, 116, or 0 for prospects)
- `--model_dir`: GCS path where model artifacts will be saved

**Optional Arguments:**
- `--dataset`: BigQuery dataset.table_name (default: configured in `config.py`)
- `--max_depth`: Maximum tree depth (default: 3)
- `--min_child_weight`: Minimum child weight (default: 5)
- `--max_delta_step`: Maximum delta step (default: 0.5)
- `--reg_lambda`: L2 regularization (default: 0.25)
- `--reg_alpha`: L1 regularization (default: 0.1)
- `--gamma`: Pruning strength (default: 0.025)
- `--lr`: Learning rate (default: 0.1)
- `--rounds`: Early stopping rounds (default: 10)

### Hyperparameter Tuning

Enable hyperparameter tuning mode for Vertex AI:

```bash
python -m proptrainer.train \
  --segment=104 \
  --model_dir=gs://your-bucket/models \
  --hypertune \
  --max_depth=5 \
  --lr=0.05
```

In hyperparameter tuning mode:
- Model is trained but **not saved**
- Evaluation metrics are reported to Vertex AI Hyperparameter Tuning
- Best hyperparameters can be selected for final training

---

## Architecture

### Module Structure

```
proptrainer/
├── __init__.py          # Package initialization
├── config.py            # Centralized configuration
├── train.py             # CLI entry point
├── model.py             # Core ML pipeline
├── features.py          # Feature definitions
├── clients.py           # GCP client setup
└── key/
    └── datakey.json     # Service account credentials
```

### Key Components

**config.py** - Centralized Configuration
- All constants, hyperparameters, and settings in one place
- Environment variable support for flexible deployment
- Easy to modify without touching code

**model.py** - ML Pipeline
- `create_queries()`: Generate train/eval SQL queries
- `get_data_from_bq()`: Fetch and preprocess data
- `scale_inputs()`: Feature scaling
- `get_estimator()`: Initialize XGBoost with proper settings
- `train_and_evaluate()`: Complete training pipeline
- `calibrate()`: Improve probability estimates
- `save_model()`: Upload artifacts to GCS

**train.py** - CLI Interface
- Argument parsing with validation
- Logging configuration
- Hyperparameter tuning support
- Robust error handling

---

## Configuration

### Environment Variables

Customize behavior via environment variables:

```bash
export PROPENSITY_DATASET="your-project.your-dataset.your-table"
export TRAINING_CUTOFF_DATE="2023-01-01"
export LOG_LEVEL="DEBUG"
```

See `config.py` for all available configuration options.

### Data Configuration

- **Training Split**: 80/20 train/validation split using deterministic hash
- **Cutoff Date**: Configurable training data cutoff (default: 2021-01-01)
- **Target**: Binary classification (TARGET_14 column)

### Model Configuration

- **Algorithm**: XGBoost with gradient boosting trees
- **Calibration**: Isotonic regression for probability calibration
- **Class Imbalance**: Handled via `scale_pos_weight`
- **Scaling**: StandardScaler (or RobustScaler for outlier-heavy data)

---

## Deployment

### Docker Container

Build and deploy the Docker container:

```bash
# Build the wheel
cd src
python setup.py sdist bdist_wheel

# Build Docker image
cd ..
docker build -t propensity-trainer:v0.2 .

# Run locally (for testing)
docker run propensity-trainer:v0.2 \
  --segment=104 \
  --model_dir=gs://your-bucket/models
```

### Vertex AI Custom Training

Deploy as a Vertex AI custom training job:

```python
from google.cloud import aiplatform

job = aiplatform.CustomContainerTrainingJob(
    display_name="propensity-training",
    container_uri="gcr.io/your-project/propensity-trainer:v0.2",
)

job.run(
    args=[
        "--segment=104",
        "--model_dir=gs://your-bucket/models",
        "--max_depth=5",
    ],
    replica_count=1,
    machine_type="n1-standard-4",
)
```

---

## What's New in v0.2

### Major Improvements

✅ **Fixed Deprecated APIs**
- Updated `CalibratedClassifierCV` to use `estimator` parameter
- Removed deprecated `use_label_encoder` from XGBoost

✅ **Modern Dependencies**
- Python 3.11 base image
- scikit-learn 1.0+
- XGBoost 1.7+
- Latest Google Cloud libraries

✅ **Centralized Configuration**
- All settings in `config.py`
- Environment variable support
- Easy customization

✅ **Type Hints**
- Full type annotations throughout codebase
- Better IDE support and error detection

✅ **Improved Error Handling**
- Comprehensive try-except blocks
- Proper error logging
- Graceful failure modes

✅ **Better Logging**
- Structured logging format
- Configurable log levels
- Detailed training progress

---

## Troubleshooting

### Common Issues

**Import Error: No module named 'proptrainer'**
```bash
# Ensure package is installed
pip install ./dist/prop_trainer-0.2-py3-none-any.whl
```

**BigQuery Permission Denied**
```bash
# Verify service account has BigQuery Data Viewer role
# Check datakey.json credentials are valid
```

**GCS Upload Failed**
```bash
# Verify service account has Storage Object Creator role
# Check model_dir path starts with gs://
```

---

## Development

### Running Tests

```bash
# TODO: Add unit tests
pytest tests/
```

### Code Quality

The codebase follows modern Python best practices:
- Type hints (PEP 484)
- Docstrings (NumPy style)
- Modular design
- Configuration management
- Comprehensive error handling

---

## License

Copyright 2022 Bed Bath & Beyond Inc.

Licensed under the Apache License, Version 2.0