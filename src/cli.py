"""
Command-line interface for the ML Pipeline.

Provides CLI arguments for:
- Model selection (--models)
- Training and test years (--train-years, --test-years)
- Force retrain flag (--force-retrain)
- Configuration file override (--config)
"""
import argparse
import logging
import sys
import os
from datetime import datetime

from src.config_loader import load_config
from src.ml_pipeline import MLPipeline
from src.ml_auto_pipeline import MLAutoPipeline


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='Flight Delay Prediction ML Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default configuration
  python -m src.cli
  
  # Train only specific models
  python -m src.cli --models random_forest xgboost
  
  # Override training years
  python -m src.cli --train-years 2019 2020 --test-years 2023
  
  # Force retrain all models
  python -m src.cli --force-retrain
  
  # Use custom configuration file
  python -m src.cli --config configs/custom_config.yaml
        """
    )
    
    # Configuration file
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default_config.yaml',
        help='Path to configuration YAML file (default: configs/default_config.yaml)'
    )
    
    # Model selection
    parser.add_argument(
        '--models',
        nargs='+',
        choices=['random_forest', 'xgboost', 'lightgbm'],
        help='Models to train (space-separated). Options: random_forest, xgboost, lightgbm'
    )
    
    # Training years
    parser.add_argument(
        '--train-years',
        nargs='+',
        type=int,
        help='Training years (space-separated integers, e.g., 2019 2020 2021)'
    )
    
    # Test years
    parser.add_argument(
        '--test-years',
        nargs='+',
        type=int,
        help='Test years (space-separated integers, e.g., 2023)'
    )
    
    # Validation years (optional)
    parser.add_argument(
        '--val-years',
        nargs='+',
        type=int,
        help='Validation years (space-separated integers). If not specified, uses year after last train year'
    )
    
    # Force retrain flag
    parser.add_argument(
        '--force-retrain',
        action='store_true',
        help='Force retraining of all models, even if saved models exist'
    )
    
    # Hyperparameter tuning
    parser.add_argument(
        '--no-tuning',
        action='store_true',
        help='Disable hyperparameter tuning'
    )

    # Automated multi-year pipeline
    parser.add_argument(
        '--auto',
        action='store_true',
        help='Run automated pipeline over all year combinations (MLAutoPipeline)'
    )
    
    # Logging level
    parser.add_argument(
        '--log-level',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Logging level (default: INFO)'
    )
    
    # Device selection
    parser.add_argument(
        '--device',
        choices=['cpu', 'gpu'],
        default='cpu',
        help='Device to use for training/tuning (default: cpu)'
    )
    
    return parser.parse_args()


def setup_logging(log_level: str) -> None:
    """
    Configure logging for the pipeline.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def configure_file_logging(config_dict: dict, log_level: str) -> None:
    """
    Configure file logging with dynamic filename based on training configuration.
    
    Args:
        config_dict: Configuration dictionary
        log_level: Logging level
    """
    # Create logs directory
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # Extract configuration for filename
    training_config = config_dict.get('training', {})
    
    models = training_config.get('models_to_train', [])
    models_str = "-".join(models) if models else "no_models"
    
    train_years = training_config.get('train_years', [])
    train_str = "-".join(map(str, train_years)) if train_years else "no_train"
    
    val_years = training_config.get('val_years', [])
    val_str = "-".join(map(str, val_years)) if val_years else "auto"
    
    test_years = training_config.get('test_years', [])
    test_str = "-".join(map(str, test_years)) if test_years else "no_test"
    
    # Generate filename
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"{timestamp}_models-{models_str}_train-{train_str}_val-{val_str}_test-{test_str}.log"
    log_path = os.path.join(log_dir, filename)
    
    # Create file handler
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(getattr(logging, log_level))
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    
    # Add handler to root logger
    logging.getLogger().addHandler(file_handler)
    
    # Log that file logging has started
    logging.getLogger(__name__).info(f"Logging to file: {log_path}")


def main() -> int:
    """
    Main entry point for the CLI.
    
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    # Parse arguments
    args = parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    try:
        # Load base configuration from file
        logger.info(f"Loading configuration from: {args.config}")
        config = load_config(args.config)
        
        # Convert config to dictionary for easier manipulation
        config_dict = _to_plain_dict(config)
        
        # Apply CLI overrides to configuration
        config_dict = apply_cli_overrides(config_dict, args, logger)
        
        # Configure file logging
        configure_file_logging(config_dict, args.log_level)
        
        # Log final configuration
        logger.info("=" * 80)
        logger.info("PIPELINE CONFIGURATION")
        logger.info("=" * 80)
        logger.info(f"Models to train: {config_dict['training']['models_to_train']}")
        logger.info(f"Training years: {config_dict['training']['train_years']}")
        logger.info(f"Validation years: {config_dict['training'].get('val_years', 'auto')}")
        logger.info(f"Test years: {config_dict['training']['test_years']}")
        logger.info(f"Hyperparameter tuning: {config_dict['training']['hyperparameter_tuning']}")
        logger.info(f"Force retrain: {args.force_retrain}")
        logger.info("=" * 80)
        
        # Initialize and run selected pipeline
        if args.auto:
            logger.info("\nInitializing ML Auto Pipeline (multi-year combinations)...")
            pipeline = MLAutoPipeline(config=config_dict)
            logger.info("Starting auto pipeline execution...")
            results = pipeline.run()
        else:
            logger.info("\nInitializing ML Pipeline...")
            pipeline = MLPipeline(config=config_dict)
            logger.info("Starting pipeline execution...")
            results = pipeline.run(force_retrain=args.force_retrain)
        
        # Check results
        if results['status'] == 'success':
            logger.info("\n[OK] Pipeline completed successfully!")
            return 0
        else:
            logger.error("\n[FAIL] Pipeline failed!")
            return 1
            
    except FileNotFoundError as e:
        logger.error(f"Configuration file not found: {e}")
        return 1
    except ValueError as e:
        logger.error(f"Invalid configuration: {e}")
        return 1
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}", exc_info=True)
        return 1


def apply_cli_overrides(config_dict: dict, args: argparse.Namespace, logger: logging.Logger) -> dict:
    """
    Apply CLI argument overrides to configuration dictionary.
    
    CLI parameters take precedence over config file values.
    
    Args:
        config_dict: Base configuration dictionary from file
        args: Parsed CLI arguments
        logger: Logger instance
        
    Returns:
        Updated configuration dictionary with CLI overrides applied
    """
    # Ensure training section exists
    if 'training' not in config_dict:
        config_dict['training'] = {}
    
    # Override models to train
    if args.models is not None:
        logger.info(f"CLI override: models_to_train = {args.models}")
        config_dict['training']['models_to_train'] = args.models
    
    # Override training years
    if args.train_years is not None:
        logger.info(f"CLI override: train_years = {args.train_years}")
        config_dict['training']['train_years'] = args.train_years
    
    # Override validation years
    if args.val_years is not None:
        logger.info(f"CLI override: val_years = {args.val_years}")
        config_dict['training']['val_years'] = args.val_years
    
    # Override test years
    if args.test_years is not None:
        logger.info(f"CLI override: test_years = {args.test_years}")
        config_dict['training']['test_years'] = args.test_years
    
    # Override hyperparameter tuning
    if args.no_tuning:
        logger.info("CLI override: hyperparameter_tuning = False")
        config_dict['training']['hyperparameter_tuning'] = False
        
    # Override device
    if args.device:
        logger.info(f"CLI override: device = {args.device}")
        config_dict['training']['device'] = args.device
    
    return config_dict

def _to_plain_dict(obj):
    """
    Recursively convert config objects (pydantic v2/v1, dataclasses, simple objects)
    into plain Python dicts/lists so CLI overrides can assign items.
    """
    # Primitives
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    # Pydantic v2
    if hasattr(obj, "model_dump") and callable(getattr(obj, "model_dump")):
        dumped = obj.model_dump()
        return _to_plain_dict(dumped)

    # Pydantic v1 / dataclass-style .dict()
    if hasattr(obj, "dict") and callable(getattr(obj, "dict")):
        dumped = obj.dict()
        return _to_plain_dict(dumped)

    # dict -> recurse
    if isinstance(obj, dict):
        return {k: _to_plain_dict(v) for k, v in obj.items()}
    # lists/tuples/sets -> recurse to list
    if isinstance(obj, (list, tuple, set)):
        return [_to_plain_dict(v) for v in obj]

    # generic object with __dict__
    if hasattr(obj, "__dict__"):
        return _to_plain_dict(vars(obj))
    # Fallback: return as-is
    return obj

if __name__ == '__main__':
    sys.exit(main())
