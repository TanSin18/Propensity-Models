"""
Configuration module for Propensity Models training pipeline.

This module centralizes all configuration parameters, constants, and settings
to make the codebase more maintainable and flexible.
"""

import os
from datetime import date
from typing import List, Dict

# ============================================================================
# Data Configuration
# ============================================================================

# Default BigQuery dataset and table
DEFAULT_DATASET = os.getenv(
    'PROPENSITY_DATASET',
    'dw-bq-data-d00.SANDBOX_ANALYTICS.dm_pc_tiny_data'
)

# Training data cutoff date (can be overridden via environment variable)
TRAINING_CUTOFF_DATE = os.getenv('TRAINING_CUTOFF_DATE', '2021-01-01')

# Train/validation split ratio (80/20 split using hash modulo)
TRAIN_SPLIT_THRESHOLD = 8
TOTAL_SPLIT_BUCKETS = 10

# Target column name
TARGET_COLUMN = 'TARGET_14'

# ============================================================================
# Model Configuration
# ============================================================================

# XGBoost default hyperparameters
XGBOOST_DEFAULTS = {
    'n_estimators': 200,
    'objective': 'binary:logistic',
    'booster': 'gbtree',
    'tree_method': 'approx',
    'importance_type': 'total_gain',
    'verbosity': 0,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'colsample_bylevel': 0.8,
    'colsample_bynode': 0.8,
}

# Default hyperparameters for training
DEFAULT_HYPERPARAMETERS = {
    'max_depth': 3,
    'min_child_weight': 5,
    'max_delta_step': 0.5,
    'reg_lambda': 0.25,
    'reg_alpha': 0.1,
    'gamma': 0.025,
    'learning_rate': 0.1,
}

# Early stopping rounds
DEFAULT_EARLY_STOPPING_ROUNDS = 10

# Random state for reproducibility
RANDOM_STATE = 777

# ============================================================================
# Calibration Configuration
# ============================================================================

CALIBRATION_METHOD = 'isotonic'
CALIBRATION_CV = 'prefit'

# ============================================================================
# Segment Configuration
# ============================================================================

# Valid customer segments
VALID_SEGMENTS = [104, 106, 108, 109, 110, 112, 114, 115, 116, 0]

# Segments requiring BBB_R_2Y filtering
SEGMENTS_WITH_BBB_R_2Y = [115, 116]

# Prospect segment identifier
PROSPECT_SEGMENT = 0

# ============================================================================
# Feature Preprocessing Configuration
# ============================================================================

# Integer columns requiring type conversion
INTEGER_COLUMNS = [
    'BBB_F_DECILE_2Y',
    'BBB_ONCOUPON_R_DECILE_2Y',
    'A_A9350N_ECONOMIC_STB_01_10',
    'BBB_INSTORE_F',
    'BBB_INSTORE_F_2Y',
    'TOTAL_TXNS_L12M',
    'BBB_R_2Y'
]

# Float columns requiring type conversion
FLOAT_COLUMNS = [
    'COUPON_ANY_AMT',
    'COUPON_SALES_Q_05',
    'COUPON_SALES_Q_08',
    'HARMON_SALES_L12M',
    'TOTAL_SALES_L12M',
    'Z_AVG_PCT_SALES_RETURNED'
]

# Columns requiring non-negative constraint
NON_NEGATIVE_COLUMNS = [
    'COUPON_SALES_Q_05',
    'COUPON_SALES_Q_08',
    'TOTAL_SALES_L12M',
    'NUM_TOTAL_ITEMS'
]

# BBB_R_2Y null fill value
BBB_R_2Y_NULL_FILL = 0

# ============================================================================
# Scaling Configuration
# ============================================================================

# Use RobustScaler for outlier-heavy data
USE_ROBUST_SCALER = False

# RobustScaler configuration
ROBUST_SCALER_CONFIG = {'unit_variance': True}

# ============================================================================
# Logging Configuration
# ============================================================================

LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# ============================================================================
# Storage Configuration
# ============================================================================

# Model artifact filenames
MODEL_ARTIFACT_NAME = 'model.joblib'
SCALER_ARTIFACT_NAME = 'scaler.pkl'
MODEL_SUBDIRECTORY = 'model'

# ============================================================================
# Hyperparameter Tuning Configuration
# ============================================================================

HYPERTUNE_METRIC_TAG = 'eval_auc'
HYPERTUNE_GLOBAL_STEP = 0

# ============================================================================
# Categorical Features (for potential future encoding)
# ============================================================================

CATEGORICAL_FEATURES = [
    's_in_trade_area',
    'A_A9350N_ECONOMIC_STB_01_10'
]

# ============================================================================
# Log Transform Features (for potential future use)
# ============================================================================

LOG_TRANSFORM_FEATURES = [
    'BBB_R_2Y',
    'A_A8642_HM_MKT_VAL',
    'BBB_INSTORE_F',
    'BBB_INSTORE_F_2Y',
    'COUPON_ANY_AMT',
    'COUPON_SALES_Q_05',
    'COUPON_SALES_Q_08',
    'RECENCY',
    'TOTAL_TXNS_L12M',
    'TOTAL_SALES_L12M',
    'BUYS_Q_01',
    'BUYS_Q_02',
    'BUYS_M_01',
    'BUYS_M_06',
    'BUYS_M_24',
    'BUYS_Q_04',
    'BUYS_Q_08',
    'NUM_TXNS'
]
