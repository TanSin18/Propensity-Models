"""
Core model training and evaluation module for Propensity Models.

This module contains all the functions needed to:
- Query and preprocess data from BigQuery
- Train and calibrate XGBoost models
- Evaluate model performance
- Save model artifacts to Google Cloud Storage
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import roc_auc_score
import joblib
import pickle
import logging
from typing import Tuple, Any

from proptrainer import features, clients, config


def create_queries(segment: int, dataset: str) -> Tuple[str, str]:
    """
    Build SQL queries for training and evaluation sets.

    Parameters
    ----------
    segment : int
        Propensity model segment.
        One of [104, 106, 108, 109, 110, 112, 114, 115, 116, 0 (prospects)]
    dataset : str
        BQ dataset.table_name with training data.

    Returns
    -------
    train_query : str
        SQL query for training data (80% split).
    eval_query : str
        SQL query for evaluation data (20% split).
    """
    time_condition = f" AND IN_HOME_DT >= DATE'{config.TRAINING_CUTOFF_DATE}'"

    segment_int = int(segment)
    if segment_int in config.SEGMENTS_WITH_BBB_R_2Y:
        seg_condition = f""" WHERE em_segment = {segment}
        AND BBB_R_2Y IS NOT NULL"""
    elif segment_int == config.PROSPECT_SEGMENT:
        seg_condition = f""" WHERE em_segment IN ({', '.join(map(str, config.SEGMENTS_WITH_BBB_R_2Y))})
        AND BBB_R_2Y IS NULL"""
    else:
        seg_condition = f" WHERE em_segment = {segment}"

    query = f"""SELECT *
    FROM {dataset}{seg_condition}{time_condition}"""

    train_query = f"""SELECT * FROM ({query})
    WHERE MOD(ABS(FARM_FINGERPRINT(CAST(COUPON_BARCODE AS STRING))), {config.TOTAL_SPLIT_BUCKETS}) < {config.TRAIN_SPLIT_THRESHOLD}"""

    eval_query = f"""SELECT * FROM ({query})
    WHERE MOD(ABS(FARM_FINGERPRINT(CAST(COUPON_BARCODE AS STRING))), {config.TOTAL_SPLIT_BUCKETS}) >= {config.TRAIN_SPLIT_THRESHOLD}"""

    return train_query, eval_query


def preprocess(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Convert data types and perform null imputation.

    Parameters
    ----------
    dataframe : pd.DataFrame
        Raw dataframe from BigQuery.

    Returns
    -------
    pd.DataFrame
        Preprocessed dataframe with proper types and null handling.
    """
    columns = list(dataframe.columns)

    # Fill null values for BBB_R_2Y
    if 'BBB_R_2Y' in columns:
        dataframe['BBB_R_2Y'].fillna(config.BBB_R_2Y_NULL_FILL, inplace=True)

    # Convert data types
    for column in columns:
        if column in config.INTEGER_COLUMNS:
            dataframe[column] = dataframe[column].astype('int')
        if column in config.FLOAT_COLUMNS:
            dataframe[column] = dataframe[column].astype('float')
        if column in config.NON_NEGATIVE_COLUMNS:
            dataframe.loc[(dataframe[column] < 0), column] = 0

    return dataframe


def get_data_from_bq(query: str) -> pd.DataFrame:
    """
    Execute BigQuery query and return preprocessed DataFrame.

    Parameters
    ----------
    query : str
        SQL query to fetch propensity data from BigQuery.

    Returns
    -------
    pd.DataFrame
        Preprocessed dataframe with proper types and null handling.
    """
    bq_client, bqstorageclient = clients.get_bq_clients()
    try:
        dataframe = bq_client.query(query).result().to_dataframe(
            bqstorage_client=bqstorageclient)
        dataframe = preprocess(dataframe)
        logging.info(f'Retrieved {len(dataframe)} rows from BigQuery.')
    except Exception as e:
        logging.error(f'Failed to retrieve data from BigQuery: {e}')
        raise
    finally:
        bq_client.close()

    return dataframe


def create_dataframe(segment: int, dataset: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create training and evaluation DataFrames from BigQuery.

    Parameters
    ----------
    segment : int
        Propensity model segment identifier.
    dataset : str
        BigQuery dataset.table_name reference.

    Returns
    -------
    train_df : pd.DataFrame
        Training data (80% split).
    eval_df : pd.DataFrame
        Evaluation data (20% split).
    """
    train_query, eval_query = create_queries(segment, dataset)
    logging.info('Fetching and preprocessing training data...')
    train_df = get_data_from_bq(train_query)
    logging.info('Fetching and preprocessing evaluation data...')
    eval_df = get_data_from_bq(eval_query)

    return train_df, eval_df


def input_fn(segment: int, df: pd.DataFrame,
              target: str = None) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate features from target variable.

    Parameters
    ----------
    segment : int
        Propensity model segment identifier.
    df : pd.DataFrame
        Input dataframe containing features and target.
    target : str, optional
        Target column name. Defaults to config.TARGET_COLUMN.

    Returns
    -------
    inputs : pd.DataFrame
        Feature columns for the specified segment.
    target : pd.Series
        Target variable values.
    """
    if target is None:
        target = config.TARGET_COLUMN

    columns = features.feature_lookup[str(segment)]
    inputs = df[columns]
    target_values = df[target]

    return inputs, target_values


def scale_inputs(train_data: pd.DataFrame, eval_data: pd.DataFrame,
                 outliers: bool = False) -> Tuple[np.ndarray, np.ndarray, Any]:
    """
    Scale training and evaluation data to zero mean and unit variance.

    Parameters
    ----------
    train_data : pd.DataFrame
        Training features.
    eval_data : pd.DataFrame
        Evaluation features.
    outliers : bool, optional
        If True, use RobustScaler for outlier-heavy data. Default is False.

    Returns
    -------
    scaled_train : np.ndarray
        Scaled training features.
    scaled_eval : np.ndarray
        Scaled evaluation features.
    scaler : StandardScaler or RobustScaler
        Fitted scaler object.
    """
    if outliers or config.USE_ROBUST_SCALER:
        scaler = RobustScaler(**config.ROBUST_SCALER_CONFIG)
    else:
        scaler = StandardScaler()

    scaled_train = scaler.fit_transform(train_data)
    scaled_eval = scaler.transform(eval_data)
    logging.info(f'Features scaled with {scaler.__class__.__name__}.')

    return scaled_train, scaled_eval, scaler


def get_base_score(y_train: pd.Series) -> float:
    """
    Compute global bias for XGBoost base_score parameter.

    The base score represents the initial prediction (prior probability)
    before any boosting iterations.

    Parameters
    ----------
    y_train : pd.Series
        Training target values (0 or 1).

    Returns
    -------
    float
        Proportion of positive class in training data.
    """
    return round(y_train.value_counts()[1] / len(y_train), 5)


def get_pos_weight(y_train: pd.Series) -> float:
    """
    Compute class weight ratio for handling imbalanced data.

    XGBoost's scale_pos_weight parameter helps handle class imbalance
    by weighting the positive class more heavily.

    Parameters
    ----------
    y_train : pd.Series
        Training target values (0 or 1).

    Returns
    -------
    float
        Ratio of negative to positive class (count_0 / count_1).
    """
    return round(y_train.value_counts()[0] / y_train.value_counts()[1], 5)


def get_estimator(y_train: pd.Series, random_state: int = None,
                  **kwargs) -> XGBClassifier:
    """
    Instantiate an XGBoost classifier with default and custom hyperparameters.

    Parameters
    ----------
    y_train : pd.Series
        Training target values (used to compute base_score and scale_pos_weight).
    random_state : int, optional
        Random seed for reproducibility. Defaults to config.RANDOM_STATE.
    **kwargs : dict
        Additional XGBoost hyperparameters to override defaults.

    Returns
    -------
    XGBClassifier
        Configured but untrained XGBoost estimator.
    """
    if random_state is None:
        random_state = config.RANDOM_STATE

    # Merge default config with custom hyperparameters
    params = {
        **config.XGBOOST_DEFAULTS,
        'base_score': get_base_score(y_train),
        'scale_pos_weight': get_pos_weight(y_train),
        'random_state': random_state,
        **kwargs
    }

    estimator = XGBClassifier(**params)
    logging.info('XGBoost Classifier initialized with custom hyperparameters.')

    return estimator


def calibrate(estimator: XGBClassifier, X_test: np.ndarray,
              y_test: pd.Series) -> CalibratedClassifierCV:
    """
    Calibrate the trained estimator using isotonic regression.

    Calibration improves probability estimates, making predicted probabilities
    more aligned with actual class frequencies.

    Parameters
    ----------
    estimator : XGBClassifier
        The trained estimator to calibrate.
    X_test : np.ndarray
        Test features for calibration.
    y_test : pd.Series
        Test labels for calibration.

    Returns
    -------
    CalibratedClassifierCV
        Calibrated estimator with improved probability estimates.
    """
    calibrated_estimator = CalibratedClassifierCV(
        estimator=estimator,
        method=config.CALIBRATION_METHOD,
        cv=config.CALIBRATION_CV
    )
    logging.info(f'Calibrating estimator with {config.CALIBRATION_METHOD} method...')
    calibrated_estimator.fit(X_test, y_test)

    return calibrated_estimator


def train_and_evaluate(segment: int, dataset: str,
                       n_rounds: int = None, **kwargs) -> Tuple[CalibratedClassifierCV, Any]:
    """
    Complete ML pipeline: data loading, training, evaluation, and calibration.

    Parameters
    ----------
    segment : int
        Propensity model segment identifier.
    dataset : str
        BigQuery dataset.table_name reference.
    n_rounds : int, optional
        Early stopping rounds. Defaults to config.DEFAULT_EARLY_STOPPING_ROUNDS.
    **kwargs : dict
        Additional hyperparameters for XGBoost.

    Returns
    -------
    calibrated_estimator : CalibratedClassifierCV
        Trained and calibrated model.
    scaler : StandardScaler or RobustScaler
        Fitted feature scaler.
    """
    if n_rounds is None:
        n_rounds = config.DEFAULT_EARLY_STOPPING_ROUNDS

    # Load and prepare data
    train_df, eval_df = create_dataframe(segment, dataset)
    train_x, train_y = input_fn(segment, train_df)
    eval_x, eval_y = input_fn(segment, eval_df)
    train_x, eval_x, scaler = scale_inputs(train_x, eval_x)

    # Initialize estimator
    estimator = get_estimator(train_y, **kwargs)

    # Log hyperparameters
    logging.info('=== Training Configuration ===')
    logging.info(f'Segment: {segment}')
    logging.info(f'Max depth: {estimator.max_depth}')
    logging.info(f'Min child weight: {estimator.min_child_weight}')
    logging.info(f'L2 regularization (lambda): {estimator.reg_lambda}')
    logging.info(f'L1 regularization (alpha): {estimator.reg_alpha}')
    logging.info(f'Pruning strength (gamma): {estimator.gamma}')
    logging.info(f'Learning rate: {estimator.learning_rate}')

    # Train model
    logging.info('Training XGBoost model...')
    estimator.fit(
        train_x,
        train_y,
        early_stopping_rounds=n_rounds,
        eval_set=[(train_x, train_y), (eval_x, eval_y)],
        eval_metric='auc',
        verbose=False
    )
    logging.info(f'Best iteration: {estimator.best_iteration}')

    # Evaluate on training set
    train_score = roc_auc_score(train_y, estimator.predict_proba(train_x)[:, 1])
    logging.info(f'Training AUC: {train_score:.4f}')

    # Evaluate on test set
    eval_score = roc_auc_score(eval_y, estimator.predict_proba(eval_x)[:, 1])
    logging.info(f'Evaluation AUC: {eval_score:.4f}')

    # Calibrate model
    calibrated_estimator = calibrate(estimator, eval_x, eval_y)

    return calibrated_estimator, scaler


def save_model(estimator: CalibratedClassifierCV, scaler: Any,
               model_dir: str) -> None:
    """
    Save trained model and scaler artifacts to Google Cloud Storage.

    Parameters
    ----------
    estimator : CalibratedClassifierCV
        Trained and calibrated model.
    scaler : StandardScaler or RobustScaler
        Fitted feature scaler.
    model_dir : str
        GCS path (gs://bucket/path) where artifacts will be saved.

    Raises
    ------
    Exception
        If uploading to GCS fails.
    """
    from google.cloud import storage
    import os

    # Local filenames
    model_filename = config.MODEL_ARTIFACT_NAME
    scaler_filename = config.SCALER_ARTIFACT_NAME

    try:
        # Save artifacts locally
        logging.info('Saving model and scaler locally...')
        with open(model_filename, 'wb') as model_file:
            joblib.dump(estimator, model_file)
        with open(scaler_filename, 'wb') as scaler_file:
            pickle.dump(scaler, scaler_file)

        # Prepare GCS paths
        gcs_model_dir = f"{model_dir}/{config.MODEL_SUBDIRECTORY}"
        model_gcs_path = f"{gcs_model_dir}/{model_filename}"
        scaler_gcs_path = f"{gcs_model_dir}/{scaler_filename}"

        # Upload to GCS
        logging.info(f'Uploading artifacts to {gcs_model_dir}...')
        storage_client = storage.Client()

        model_blob = storage.blob.Blob.from_string(model_gcs_path, client=storage_client)
        model_blob.upload_from_filename(model_filename)
        logging.info(f'Model uploaded to {model_gcs_path}')

        scaler_blob = storage.blob.Blob.from_string(scaler_gcs_path, client=storage_client)
        scaler_blob.upload_from_filename(scaler_filename)
        logging.info(f'Scaler uploaded to {scaler_gcs_path}')

        # Cleanup local files
        os.remove(model_filename)
        os.remove(scaler_filename)
        logging.info('Local artifacts cleaned up.')

        logging.info(f'Successfully saved model and scaler to {gcs_model_dir}')

    except Exception as e:
        logging.error(f'Failed to save model artifacts: {e}')
        raise
