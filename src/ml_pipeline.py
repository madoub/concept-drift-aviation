"""
ML Pipeline orchestration module for flight delay prediction.
"""
import logging
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd

from src.data_pipeline import DataPipeline
from src.feature_engineer import FlightFeatureEngineer
from src.data_splitter import TemporalDataSplitter
from src.hyperparameter_tuner import HyperparameterTuner
from src.model_evaluator import ModelEvaluator
from src.mlflow_manager import MLflowModelManager
from src.outlier_detector import OutlierDetector


class MLPipeline:
    """
    Orchestrates the complete ML pipeline for flight delay prediction.
    
    Integrates:
    - Data loading and validation (DataPipeline)
    - Feature engineering (FlightFeatureEngineer)
    - Temporal data splitting (TemporalDataSplitter)
    - Hyperparameter tuning (HyperparameterTuner)
    - Model evaluation (ModelEvaluator)
    - Model persistence (MLflowModelManager)
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the ML Pipeline.
        
        Args:
            config: Configuration dictionary containing all pipeline parameters
        """
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        # Initialize components
        self.logger.info("Initializing ML Pipeline components...")
        
        # Data pipeline
        self.data_pipeline: Optional[DataPipeline] = None
        
        # Feature engineer
        self.feature_engineer = FlightFeatureEngineer(config=config.get('features', {}))
        
        # Outlier detector
        self.outlier_detector = OutlierDetector(config=config)
        
        # Data splitter
        train_years = config.get('training', {}).get('train_years', [2019])
        test_years = config.get('training', {}).get('test_years', [2023])
        val_years = config.get('training', {}).get('val_years')
        
        self.splitter = TemporalDataSplitter(
            train_years=train_years,
            test_years=test_years,
            val_years=val_years
        )
        
        # Hyperparameter tuner
        tuner_config = {
            'n_cv_folds': config.get('training', {}).get('n_cv_folds', 5),
            'n_tuning_iterations': config.get('training', {}).get('n_tuning_iterations', 50),
            'random_seed': config.get('random_seed', 42),
            'device': config.get('training', {}).get('device', 'cpu')
        }
        self.tuner = HyperparameterTuner(config=tuner_config)
        
        # Model evaluator
        self.evaluator = ModelEvaluator()
        
        # MLflow model manager
        mlflow_uri = config.get('mlflow_tracking_uri', 'mlruns')
        self.mlflow_manager = MLflowModelManager(
            tracking_uri=mlflow_uri,
            experiment_name='flight-delay-prediction'
        )
        
        self.logger.info("[OK] ML Pipeline initialized successfully")
    
    def run(self, force_retrain: bool = False) -> Dict:
        """
        Run the complete ML pipeline.
        
        Executes all steps sequentially:
        1. Data loading, validation, feature engineering, and splitting
        2. Model training (or loading existing models)
        3. Model evaluation on validation and test sets
        4. Report generation
        
        Args:
            force_retrain: If True, retrain models even if saved models exist
            
        Returns:
            Dictionary containing pipeline results:
            {
                'models': Dict[str, BaseEstimator],
                'evaluation': pd.DataFrame,
                'tuning_results': Dict,
                'status': str
            }
            
        Raises:
            Exception: If any pipeline step fails, logs error and stops execution
        """
        self.logger.info("=" * 80)
        self.logger.info("STARTING ML PIPELINE")
        self.logger.info("=" * 80)
        
        results = {
            'models': {},
            'evaluation': None,
            'tuning_results': {},
            'status': 'failed'
        }
        
        try:
            # Step 1: Load and prepare data
            self.logger.info("\n[STEP 1/4] Loading and preparing data...")
            try:
                train_df, val_df, test_df = self._load_and_prepare_data()
                self.logger.info("[OK] Step 1 completed successfully")
            except Exception as e:
                self.logger.error(f"[FAIL] Step 1 failed: {str(e)}")
                self.logger.error("Pipeline stopped at data loading/preparation stage")
                raise
            
            # Step 2: Train or load models
            self.logger.info("\n[STEP 2/4] Training models...")
            try:
                models = self._train_models(
                    train_df['X'], 
                    train_df['y'],
                    force_retrain=force_retrain
                )
                
                if not models:
                    raise ValueError("No models were successfully trained")
                
                results['models'] = models
                results['tuning_results'] = self.tuner.get_all_results()
                self.logger.info("[OK] Step 2 completed successfully")
            except Exception as e:
                self.logger.error(f"[FAIL] Step 2 failed: {str(e)}")
                self.logger.error("Pipeline stopped at model training stage")
                raise
            
            # Step 3: Evaluate models
            self.logger.info("\n[STEP 3/4] Evaluating models...")
            try:
                evaluation_results = self._evaluate_models(
                    models=models,
                    datasets={
                        'val': (val_df['X'], val_df['y']),
                        'test': (test_df['X'], test_df['y'])
                    }
                )
                results['evaluation'] = evaluation_results
                self.logger.info("[OK] Step 3 completed successfully")
            except Exception as e:
                self.logger.error(f"[FAIL] Step 3 failed: {str(e)}")
                self.logger.error("Pipeline stopped at model evaluation stage")
                raise
            
            # Step 4: Generate report
            self.logger.info("\n[STEP 4/4] Generating evaluation report...")
            try:
                self._generate_report()
                self.logger.info("[OK] Step 4 completed successfully")
            except Exception as e:
                self.logger.error(f"[FAIL] Step 4 failed: {str(e)}")
                self.logger.warning("Report generation failed, but pipeline results are available")
                # Don't raise here - report generation failure shouldn't stop the pipeline
            
            # Mark as successful
            results['status'] = 'success'
            
            # Log summary
            self._log_pipeline_summary(results)
            
            self.logger.info("\n" + "=" * 80)
            self.logger.info("ML PIPELINE COMPLETED SUCCESSFULLY")
            self.logger.info("=" * 80)
            
            return results
            
        except Exception as e:
            self.logger.error(f"\n{'=' * 80}")
            self.logger.error(f"ML PIPELINE FAILED")
            self.logger.error(f"Error: {str(e)}")
            self.logger.error(f"{'=' * 80}")
            
            # Return partial results if available
            return results
    
    def _log_pipeline_summary(self, results: Dict) -> None:
        """
        Log a summary of pipeline results.
        
        Args:
            results: Pipeline results dictionary
        """
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PIPELINE SUMMARY")
        self.logger.info("=" * 80)
        
        # Models trained
        models = results.get('models', {})
        self.logger.info(f"Models trained: {len(models)}")
        for model_name in models.keys():
            self.logger.info(f"  - {model_name}")
        
        # Best model
        evaluation = results.get('evaluation')
        if evaluation is not None and len(evaluation) > 0:
            best_model = evaluation.iloc[0]
            self.logger.info(f"\nBest model (by validation MAE): {best_model['model']}")
            self.logger.info(f"  Validation MAE: {best_model['val_mae']:.4f}")
            self.logger.info(f"  Test MAE: {best_model['test_mae']:.4f}")
            self.logger.info(f"  Test R²: {best_model['test_r2']:.4f}")
        
        self.logger.info("=" * 80)
    
    def _load_and_prepare_data(self) -> Tuple[Dict, Dict, Dict]:
        """
        Load data, engineer features, and split into train/val/test sets.
        
        Returns:
            Tuple of (train_dict, val_dict, test_dict) where each dict contains:
            {'X': features_df, 'y': labels_series}
        """
        # Get configuration
        data_dir = self.config.get('data', {}).get('data_dir', 'data/Flights_20')
        train_years = self.config.get('training', {}).get('train_years', [2019])
        val_years = self.config.get('training', {}).get('val_years')
        test_years = self.config.get('training', {}).get('test_years', [2023])
        
        # Combine all years for data loading
        all_years = list(set(train_years + (val_years or []) + test_years))
        
        # Initialize and run data pipeline
        self.logger.info(f"Loading data from {data_dir} for years: {all_years}")
        self.data_pipeline = DataPipeline(
            data_dir=data_dir,
            years=all_years,
            output_dir='data/processed'
        )
        
        df_validated, validation_report = self.data_pipeline.run(save_format='parquet')
        
        self.logger.info(f"[OK] Data loaded: {len(df_validated):,} records")
        
        # Split data by years
        self.logger.info("Splitting data by years...")
        train_df, val_df, test_df = self.splitter.split(df_validated)
        
        # Engineer features on training data (fit)
        self.logger.info("Engineering features on training data...")
        y_train = self.feature_engineer.create_label(train_df)
        X_train = self.feature_engineer.fit_transform(train_df, y_train)

        # Save fitted transformers
        transformers_dir = Path('models/transformers')
        self.feature_engineer.save_transformers(str(transformers_dir))
        
        # Engineer features on validation data (transform)
        self.logger.info("Engineering features on validation data...")
        X_val = self.feature_engineer.transform(val_df)
        y_val = self.feature_engineer.create_label(val_df)
        
        # Engineer features on test data (transform)
        self.logger.info("Engineering features on test data...")
        X_test = self.feature_engineer.transform(test_df)
        y_test = self.feature_engineer.create_label(test_df)
        
        self.logger.info(f"[OK] Features engineered: {len(X_train.columns)} features")
        
        return (
            {'X': X_train, 'y': y_train},
            {'X': X_val, 'y': y_val},
            {'X': X_test, 'y': y_test}
        )
    
    def _train_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        force_retrain: bool = False
    ) -> Dict:
        """
        Train or load models based on configuration.
        
        Implements model reuse logic:
        - If force_retrain=False, checks for existing models with matching configuration
        - Validates metadata of existing models (train_years, features)
        - Loads existing models if valid, otherwise trains new ones
        - If force_retrain=True, always trains new models
        
        Args:
            X_train: Training features
            y_train: Training labels
            force_retrain: If True, retrain even if saved models exist
            
        Returns:
            Dictionary mapping model names to trained models
        """
        models_to_train = self.config.get('training', {}).get('models_to_train', ['random_forest'])
        hyperparameter_tuning = self.config.get('training', {}).get('hyperparameter_tuning', False)
        train_years = self.config.get('training', {}).get('train_years', [2019])
        
        models = {}
        
        # Log retraining mode
        if force_retrain:
            self.logger.info("Force retrain enabled - will retrain all models")
        else:
            self.logger.info("Checking for existing models to reuse...")
            
        # --- Outlier Removal ---
        # Combine X and y for outlier detection
        self.logger.info("Applying outlier removal to training data...")
        train_df_temp = X_train.copy()
        target_col = 'target_for_outlier_removal'
        train_df_temp[target_col] = y_train
        
        # Remove outliers
        train_df_cleaned = self.outlier_detector.remove_outliers(train_df_temp, target_col)
        
        # Update X_train and y_train
        X_train = train_df_cleaned.drop(columns=[target_col])
        y_train = train_df_cleaned[target_col]
        self.logger.info(f"Training data shape after outlier removal: {X_train.shape}")
        # -----------------------
        
        for model_name in models_to_train:
            self.logger.info(f"\n{'=' * 80}")
            self.logger.info(f"Processing model: {model_name}")
            self.logger.info(f"{'=' * 80}")
            
            # Check if model exists and should be reused
            if not force_retrain:
                existing_model = self._check_and_load_existing_model(
                    model_name, 
                    train_years,
                    X_train.columns.tolist()
                )
                if existing_model is not None:
                    models[model_name] = existing_model
                    self.logger.info(f"[OK] Reusing existing model for {model_name}")
                    continue
                else:
                    self.logger.info(f"No valid existing model found, will train new {model_name}")
            else:
                self.logger.info(f"Force retrain: training new {model_name}")
            
            # Train new model
            self.logger.info(f"Training new model: {model_name}")
            
            model = None
            
            # Perform hyperparameter tuning if enabled
            if hyperparameter_tuning:
                self.logger.info(f"Hyperparameter tuning enabled for {model_name}.")
                # Tune with search space
                try:
                    tuned_model, best_params = self.tuner.tune(
                        X_train, y_train, model_name, None
                    )
                    model = tuned_model
                    self.logger.info(f"[OK] Training/Tuning completed for {model_name}")
                except Exception as e:
                    self.logger.error(f"Failed to train/tune {model_name}: {str(e)}")
                    self.logger.error(traceback.format_exc())
                    continue
            else:
                self.logger.info(f"Hyperparameter tuning disabled. Training with default parameters.")
                # Train with fixed default parameters
                try:
                    default_params = self.config.get('model_params', {}).get(model_name, {})
                    tuned_model, best_params = self.tuner.tune(
                        X_train, y_train, model_name, None, default_params=default_params
                    )
                    model = tuned_model
                    self.logger.info(f"[OK] Training/Tuning completed for {model_name}")
                except Exception as e:
                    self.logger.error(f"Failed to train/tune {model_name}: {str(e)}")
                    self.logger.error(traceback.format_exc())
                    continue
            
            if model is None:
                self.logger.error(f"Failed to train {model_name}, skipping...")
                continue

            # Save model to MLflow
            self._save_model_to_mlflow(
                model, 
                model_name, 
                train_years, 
                X_train.columns.tolist(),
                input_example=X_train.head()
            )
            
            models[model_name] = model
        
        return models
    
    def _check_and_load_existing_model(
        self,
        model_name: str,
        train_years: List[int],
        feature_columns: List[str]
    ) -> Optional[object]:
        """
        Check if a model exists and load it if valid.
        
        Implements model reuse detection:
        - Searches for existing models with matching model_name and train_years
        - Validates metadata (train_years, feature_columns) matches current configuration
        - Loads model if validation passes
        - Returns None if no valid model found (triggers retraining)
        
        Args:
            model_name: Name of the model
            train_years: Training years to match
            feature_columns: Expected feature columns to validate
            
        Returns:
            Loaded model if found and valid, None otherwise
        """
        self.logger.info(f"Checking for existing model: {model_name}")
        
        # Check if model exists with matching configuration
        existing_run = self.mlflow_manager.get_model_by_config(
            model_name=model_name,
            train_years=train_years
        )
        
        if existing_run is None:
            self.logger.info(f"  No existing model found for {model_name}")
            return None
        
        # Log found model info
        training_date = existing_run.get('training_date', 'unknown')
        self.logger.info(f"  Found existing model trained on: {training_date}")
        
        # Validate metadata
        run_id = existing_run['run_id']
        validation_result = self.mlflow_manager.validate_model_metadata(
            run_id=run_id,
            expected_train_years=train_years,
            expected_feature_columns=feature_columns
        )
        
        if not validation_result['valid']:
            self.logger.warning(f"  Existing model metadata validation failed:")
            for mismatch in validation_result['mismatches']:
                self.logger.warning(f"    - {mismatch}")
            self.logger.warning(f"  Model configuration does not match current setup")
            self.logger.info(f"  Will retrain {model_name} with current configuration")
            return None
        
        # Metadata validation passed
        self.logger.info(f"  [OK] Model metadata validation passed")
        
        # Load the model
        try:
            model = self.mlflow_manager.load_model(run_id, model_name)
            self.logger.info(f"  [OK] Successfully loaded existing model from run_id: {run_id}")
            
            # Log model metrics if available
            metrics = existing_run.get('metrics', {})
            if 'val_mae' in metrics:
                self.logger.info(f"  Previous validation MAE: {metrics['val_mae']:.4f}")
            
            return model
        except Exception as e:
            self.logger.error(f"  Failed to load existing model: {str(e)}")
            self.logger.info(f"  Will retrain {model_name}")
            return None
    
    def _save_model_to_mlflow(
        self,
        model: object,
        model_name: str,
        train_years: List[int],
        feature_columns: List[str],
        input_example: Optional[pd.DataFrame] = None
    ) -> None:
        """
        Save model to MLflow with metadata.
        
        Args:
            model: Trained model
            model_name: Name of the model
            train_years: Training years
            feature_columns: List of feature column names
            input_example: Optional sample of input data
        """
        self.logger.info(f"Saving {model_name} to MLflow...")
        
        # Get model parameters
        params = model.get_params() if hasattr(model, 'get_params') else {}
        
        # Get tuning results if available
        tuning_results = self.tuner.get_cv_results(model_name)
        
        # Prepare metrics for MLflow
        mlflow_metrics = {}
        
        if tuning_results:
            mlflow_metrics['best_cv_score'] = tuning_results.get('best_cv_score', 0)
            mlflow_metrics['tuning_time_seconds'] = tuning_results.get('tuning_time_seconds', 0)
            mlflow_metrics['n_features'] = tuning_results.get('n_features', 0)
            mlflow_metrics['n_samples'] = tuning_results.get('n_samples', 0)
        
        # Prepare metadata
        metadata = {
            'train_years': train_years,
            'feature_columns': feature_columns,
            'n_features': len(feature_columns)
        }
        
        # Log model to MLflow
        run_id = self.mlflow_manager.log_model(
            model=model,
            model_name=model_name,
            params=params,
            metrics=mlflow_metrics,
            metadata=metadata,
            input_example=input_example
        )
        
        self.logger.info(f"[OK] Model saved to MLflow with run_id: {run_id}")
    
    def _evaluate_models(
        self,
        models: Dict,
        datasets: Dict[str, Tuple[pd.DataFrame, pd.Series]]
    ) -> pd.DataFrame:
        """
        Evaluate all models on validation and test sets.
        
        Args:
            models: Dictionary of trained models
            datasets: Dictionary with 'val' and 'test' datasets
            
        Returns:
            DataFrame with evaluation results
        """
        X_val, y_val = datasets['val']
        X_test, y_test = datasets['test']
        
        # Compare models
        comparison_df = self.evaluator.compare_models(
            models=models,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test
        )
        
        # Persist evaluation metrics to MLflow for each model
        try:
            train_years = self.config.get('training', {}).get('train_years', [2019])
            for model_name in models.keys():
                # Find matching MLflow run for current configuration
                run_info = self.mlflow_manager.get_model_by_config(
                    model_name=model_name,
                    train_years=train_years
                )
                if run_info is None:
                    self.logger.warning(f"No MLflow run found for model '{model_name}' and train_years={train_years}; skipping metric logging")
                    continue
                run_id = run_info['run_id']

                # Extract metrics for this model from the comparison DataFrame
                row = comparison_df[comparison_df['model'] == model_name]
                if row.empty:
                    self.logger.warning(f"No evaluation row found for '{model_name}' in comparison results")
                    continue
                r = row.iloc[0]
                eval_metrics = {
                    'val_mae': float(r['val_mae']),
                    'val_rmse': float(r['val_rmse']),
                    'val_r2': float(r['val_r2']),
                    'test_mae': float(r['test_mae']),
                    'test_rmse': float(r['test_rmse']),
                    'test_r2': float(r['test_r2'])
                }

                ok = self.mlflow_manager.update_run_metrics(run_id, eval_metrics)
                if ok:
                    self.logger.info(
                        f"[OK] Logged evaluation metrics to MLflow for {model_name} (run_id={run_id})"
                    )
                else:
                    self.logger.error(
                        f"[FAIL] Failed to log evaluation metrics to MLflow for {model_name} (run_id={run_id})"
                    )
        except Exception as e:
            self.logger.error(f"Error while persisting evaluation metrics to MLflow: {str(e)}")
        
        return comparison_df
    
    def _generate_report(self) -> None:
        """Generate evaluation report."""
        report_dir = Path('reports')
        report_dir.mkdir(parents=True, exist_ok=True)
        
        report_path = report_dir / 'model_evaluation'
        self.evaluator.generate_report(str(report_path))
        
        self.logger.info(f"[OK] Evaluation report saved to {report_dir}")
