# Changelog

All notable changes to the Propensity Models Training Pipeline will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2025-11-04

### Added

- **Centralized Configuration Module** (`config.py`)
  - All constants, hyperparameters, and settings in one location
  - Environment variable support for flexible deployment
  - Easy customization without code changes

- **Type Hints Throughout Codebase**
  - Full type annotations for all functions
  - Better IDE support and error detection
  - Improved code documentation

- **Comprehensive Error Handling**
  - Try-except blocks with proper error propagation
  - Detailed error logging with context
  - Graceful failure modes with cleanup
  - Input validation for segment parameter

- **Improved Logging System**
  - Structured logging format
  - Configurable log levels via environment variables
  - Detailed training progress tracking
  - Better debugging information

- **Enhanced Documentation**
  - Comprehensive README with examples
  - Function docstrings in NumPy style
  - Architecture documentation
  - Deployment guides

### Changed

- **Fixed Deprecated APIs**
  - Updated `CalibratedClassifierCV` to use `estimator` instead of `base_estimator`
  - Removed deprecated `use_label_encoder` parameter from XGBClassifier
  - Fixed boolean comparison (`outliers == True` → `if outliers`)

- **Modernized Dependencies**
  - Updated Python base image from 3.7.13 to 3.11
  - Updated scikit-learn from 0.24.2 to 1.0.0+
  - Updated XGBoost from 1.5.2 to 1.7.0+
  - Updated pandas from 1.1.5 to 1.3.5+
  - Updated numpy from 1.19.5 to 1.21.0+
  - Updated all Google Cloud libraries to latest stable versions
  - Added version ranges instead of pinned versions for flexibility

- **Refactored `model.py`**
  - Added type hints to all functions
  - Improved docstrings with parameter and return type documentation
  - Better error handling in BigQuery operations
  - Cleaner code structure with config-driven values
  - Enhanced logging throughout the pipeline

- **Refactored `train.py`**
  - Improved argument parser with better help text
  - Added segment validation
  - Better logging of training configuration
  - Eliminated code duplication in hyperparameter handling
  - Proper error handling with exit codes

- **Updated `setup.py`**
  - Bumped version to 0.2
  - Updated minimum Python requirement to 3.8
  - Modernized package dependencies with version ranges
  - Better package metadata

- **Updated `Dockerfile`**
  - Changed base image to Python 3.11-slim
  - Updated package version reference to 0.2
  - Added `--no-cache-dir` flag for smaller image size
  - Improved layer caching

### Improved

- **Code Quality**
  - Eliminated hardcoded values (dates, dataset names, etc.)
  - Removed unused imports
  - Consistent naming conventions
  - Better separation of concerns
  - More modular design

- **Configuration Management**
  - All configuration in centralized `config.py`
  - Environment variable support for deployment flexibility
  - Clear documentation of all configuration options

- **Preprocessing**
  - Cleaner data type conversion logic
  - Config-driven column lists
  - Better null handling

- **Model Training**
  - Config-driven hyperparameters
  - Better logging of model configuration
  - Improved metrics reporting

- **Artifact Management**
  - Better error handling in GCS uploads
  - Local file cleanup after upload
  - More informative logging

### Removed

- Deprecated parameter `use_label_encoder` from XGBoost calls
- Deprecated parameter `base_estimator` from CalibratedClassifierCV
- Hardcoded date values
- Hardcoded dataset names
- Unused import `compute_class_weight`

### Security

- No changes to credential management (still uses service account JSON)
- Recommend reviewing credential storage best practices

### Performance

- No significant performance changes
- Smaller Docker images due to `--no-cache-dir`

### Known Issues

- Tests directory contains duplicate code that should be refactored
- Service account credentials stored in package data (consider using Workload Identity)
- No unit tests yet (marked as TODO)

---

## [0.1.0] - 2022-XX-XX

### Added

- Initial release
- XGBoost training pipeline for propensity models
- Support for 9 customer segments (104, 106, 108, 109, 110, 112, 114, 115, 116) + prospects
- BigQuery data integration
- Google Cloud Storage artifact saving
- Vertex AI hyperparameter tuning support
- Model calibration with isotonic regression
- Docker containerization
- Basic CLI interface

---

## Future Improvements

### Planned for 0.3.0

- [ ] Add comprehensive unit tests with mocking
- [ ] Refactor tests directory to eliminate code duplication
- [ ] Add data validation schemas
- [ ] Implement monitoring/metrics collection
- [ ] Add feature engineering documentation
- [ ] Create abstraction layer for cloud services
- [ ] Add CI/CD pipeline configuration
- [ ] Improve credential management (use Workload Identity)
- [ ] Add model versioning and experiment tracking
- [ ] Performance optimizations for large datasets
