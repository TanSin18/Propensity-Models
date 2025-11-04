
"""
Training script entry point for Propensity Models.

This module provides the CLI interface for training XGBoost models
on customer propensity data, with support for hyperparameter tuning.
"""

from proptrainer import model, config
import argparse
import logging
import sys
from sklearn.metrics import roc_auc_score
from typing import Any

from hypertune import HyperTune

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT,
    stream=sys.stdout
)
logger = logging.getLogger(__name__)


def create_parser() -> argparse.ArgumentParser:
    """
    Create and configure the argument parser for training.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser with all training parameters.
    """
    parser = argparse.ArgumentParser(
        description='Train XGBoost propensity models with optional hyperparameter tuning.'
    )

    # Required arguments
    parser.add_argument(
        '--segment',
        help=f'Propensity segment to train. Valid values: {config.VALID_SEGMENTS}',
        type=int,
        required=True
    )
    parser.add_argument(
        '--model_dir',
        help='GCS location to save model artifacts (gs://bucket/path)',
        type=str,
        required=True
    )

    # Optional arguments
    parser.add_argument(
        '--dataset',
        help='BigQuery dataset.table_name with training data.',
        default=config.DEFAULT_DATASET,
        type=str,
        required=False
    )

    # Hyperparameter tuning flag
    parser.add_argument(
        '--hypertune',
        help='Enable hyperparameter tuning mode (reports metrics to Vertex AI).',
        action='store_true',
        default=False
    )

    # XGBoost hyperparameters
    parser.add_argument(
        '--max_depth',
        help='Maximum tree depth for XGBoost.',
        default=config.DEFAULT_HYPERPARAMETERS['max_depth'],
        type=int,
        required=False
    )
    parser.add_argument(
        '--min_child_weight',
        help='Minimum sum of instance weight needed in a child.',
        default=config.DEFAULT_HYPERPARAMETERS['min_child_weight'],
        type=int,
        required=False
    )
    parser.add_argument(
        '--max_delta_step',
        help='Maximum delta step for weight estimation.',
        default=config.DEFAULT_HYPERPARAMETERS['max_delta_step'],
        type=float,
        required=False
    )
    parser.add_argument(
        '--reg_lambda',
        help='L2 regularization term on weights.',
        default=config.DEFAULT_HYPERPARAMETERS['reg_lambda'],
        type=float,
        required=False
    )
    parser.add_argument(
        '--reg_alpha',
        help='L1 regularization term on weights.',
        default=config.DEFAULT_HYPERPARAMETERS['reg_alpha'],
        type=float,
        required=False
    )
    parser.add_argument(
        '--gamma',
        help='Minimum loss reduction required for split (pruning strength).',
        default=config.DEFAULT_HYPERPARAMETERS['gamma'],
        type=float,
        required=False
    )
    parser.add_argument(
        '--rounds',
        help='Early stopping rounds.',
        default=config.DEFAULT_EARLY_STOPPING_ROUNDS,
        type=int,
        required=False
    )
    parser.add_argument(
        '--lr',
        help='Learning rate (eta).',
        default=config.DEFAULT_HYPERPARAMETERS['learning_rate'],
        type=float,
        required=False
    )

    return parser


def main() -> None:
    """
    Main entry point for training script.

    Raises
    ------
    ValueError
        If segment is invalid.
    Exception
        If training or model saving fails.
    """
    try:
        args = create_parser().parse_args()

        # Log environment info
        logger.info('=' * 60)
        logger.info('Propensity Model Training')
        logger.info('=' * 60)
        logger.info(f'Python version: {sys.version.split()[0]}')
        logger.info(f'Segment: {args.segment}')
        logger.info(f'Dataset: {args.dataset}')
        logger.info(f'Model directory: {args.model_dir}')
        logger.info(f'Hyperparameter tuning: {args.hypertune}')
        logger.info('=' * 60)

        # Validate segment
        if args.segment not in config.VALID_SEGMENTS:
            raise ValueError(
                f"Invalid segment: {args.segment}. "
                f"Valid segments are: {config.VALID_SEGMENTS}"
            )

        # Prepare hyperparameters
        hyperparams = {
            'max_depth': args.max_depth,
            'min_child_weight': args.min_child_weight,
            'max_delta_step': args.max_delta_step,
            'reg_lambda': args.reg_lambda,
            'reg_alpha': args.reg_alpha,
            'gamma': args.gamma,
            'learning_rate': args.lr
        }

        if args.hypertune:
            # Hyperparameter tuning mode (no calibration, no saving)
            logger.info('Running in hyperparameter tuning mode...')

            train_data, eval_data = model.create_dataframe(args.segment, args.dataset)
            train_x, train_y = model.input_fn(args.segment, train_data)
            eval_x, eval_y = model.input_fn(args.segment, eval_data)
            train_x, eval_x, scaler = model.scale_inputs(train_x, eval_x)

            estimator = model.get_estimator(train_y, **hyperparams)

            logger.info('=== Hyperparameter Configuration ===')
            logger.info(f'Max depth: {estimator.max_depth}')
            logger.info(f'Min child weight: {estimator.min_child_weight}')
            logger.info(f'Pruning strength (gamma): {estimator.gamma}')
            logger.info(f'Learning rate: {estimator.learning_rate}')
            logger.info(f'L2 regularization: {estimator.reg_lambda}')
            logger.info(f'L1 regularization: {estimator.reg_alpha}')
            logger.info('=' * 60)

            # Train model
            estimator.fit(
                train_x,
                train_y,
                early_stopping_rounds=args.rounds,
                eval_set=[(train_x, train_y), (eval_x, eval_y)],
                eval_metric='auc',
                verbose=False
            )

            logger.info(f'Best iteration: {estimator.best_iteration}')

            # Evaluate
            train_score = roc_auc_score(train_y, estimator.predict_proba(train_x)[:, 1])
            logger.info(f'Training AUC: {train_score:.4f}')

            eval_score = roc_auc_score(eval_y, estimator.predict_proba(eval_x)[:, 1])
            logger.info(f'Evaluation AUC: {eval_score:.4f}')

            # Report to Vertex AI Hyperparameter Tuning
            hpt = HyperTune()
            hpt.report_hyperparameter_tuning_metric(
                hyperparameter_metric_tag=config.HYPERTUNE_METRIC_TAG,
                metric_value=eval_score,
                global_step=config.HYPERTUNE_GLOBAL_STEP
            )
            logger.info('Reported metrics to Vertex AI Hyperparameter Tuning.')

        else:
            # Standard training mode (with calibration and saving)
            logger.info('Running in standard training mode...')

            estimator, scaler = model.train_and_evaluate(
                args.segment,
                args.dataset,
                n_rounds=args.rounds,
                **hyperparams
            )

            model.save_model(estimator, scaler, args.model_dir)
            logger.info('Training completed successfully!')

    except ValueError as e:
        logger.error(f'Validation error: {e}')
        sys.exit(1)
    except Exception as e:
        logger.exception('Fatal error during training')
        sys.exit(1)
        

if __name__ == "__main__":
    main()
