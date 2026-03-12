"""
MLflow model management module for flight delay prediction.
"""
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.base import BaseEstimator
import pandas as pd

class MLflowModelManager:
    """
    Manages model persistence and tracking using MLflow.
    
    Provides functionality for:
    - Logging models with parameters and metrics
    - Loading saved models
    - Checking model existence
    - Validating model metadata
    """
    
    def __init__(
        self, 
        tracking_uri: str = "mlruns", 
        experiment_name: str = "flight-delay-prediction"
    ):
        """
        Initialize the MLflow Model Manager.
        
        Args:
            tracking_uri: MLflow tracking URI (directory path or server URL)
            experiment_name: Name of the MLflow experiment
        """
        self.logger = logging.getLogger(__name__)
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        
        # Set up MLflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        
        # Initialize MLflow client
        self.client = MlflowClient()
        
        self.logger.info(f"MLflow tracking URI: {tracking_uri}")
        self.logger.info(f"MLflow experiment: {experiment_name}")
    
    def log_model(
        self,
        model: BaseEstimator,
        model_name: str,
        params: Dict[str, Any],
        metrics: Dict[str, float],
        artifacts: Optional[Dict[str, str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        input_example: Optional[pd.DataFrame] = None,
        run_name: Optional[str] = None
    ) -> str:
        """
        Log model with MLflow, including parameters and metrics.
        
        Args:
            model: Trained model to log
            model_name: Name of the model (e.g., 'random_forest', 'xgboost')
            params: Model hyperparameters to log
            metrics: Evaluation metrics to log (e.g., MAE, RMSE, R²)
            artifacts: Optional dictionary of artifact paths to log
                      Format: {artifact_name: file_path}
            metadata: Optional metadata to store as tags
                     (e.g., train_years, feature_columns, training_date)
            input_example: Optional sample of input data for signature inference
        
        Returns:
            MLflow run ID for the logged model
        """
        self.logger.info(f"Logging model '{model_name}' to MLflow...")
        
        with mlflow.start_run(run_name=(run_name or model_name)) as run:
            # Log parameters
            if params:
                self.logger.info(f"  Logging {len(params)} parameters...")
                mlflow.log_params(params)
            
            # Log metrics
            if metrics:
                self.logger.info(f"  Logging {len(metrics)} metrics...")
                mlflow.log_metrics(metrics)
            
            # Log metadata as tags
            if metadata:
                self.logger.info(f"  Logging {len(metadata)} metadata tags...")
                for key, value in metadata.items():
                    # Convert to string for MLflow tags
                    mlflow.set_tag(key, str(value))
            
            # Always log model name and training timestamp
            mlflow.set_tag("model_name", model_name)
            mlflow.set_tag("training_date", datetime.now().isoformat())
            
            # Log the model
            self.logger.info(f"  Logging model artifact...")
            # Use correct 'artifact_path' to store under run's artifacts
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path=model_name,
                input_example=input_example
            )
            
            # Log additional artifacts
            if artifacts:
                self.logger.info(f"  Logging {len(artifacts)} additional artifacts...")
                for artifact_name, artifact_path in artifacts.items():
                    if Path(artifact_path).exists():
                        mlflow.log_artifact(artifact_path, artifact_name)
                    else:
                        self.logger.warning(f"  Artifact not found: {artifact_path}")
            
            run_id = run.info.run_id
            self.logger.info(f"[OK] Model logged successfully with run_id: {run_id}")
            
            return run_id

    def load_model(
        self, 
        run_id: str, 
        model_name: str
    ) -> BaseEstimator:
        """
        Load model from MLflow by run_id.
        
        Args:
            run_id: MLflow run ID
            model_name: Name of the model artifact to load
        
        Returns:
            Loaded model instance
            
        Raises:
            Exception: If model cannot be loaded
        """
        self.logger.info(f"Loading model '{model_name}' from run_id: {run_id}...")
        
        try:
            model_uri = f"runs:/{run_id}/{model_name}"
            model = mlflow.sklearn.load_model(model_uri)
            
            self.logger.info(f"[OK] Model loaded successfully")
            return model
            
        except Exception as e:
            self.logger.error(f"[FAIL] Failed to load model: {str(e)}")
            raise

    def update_run_metrics(
        self,
        run_id: str,
        metrics: Dict[str, float],
        step: Optional[int] = None
    ) -> bool:
        """
        Update an existing MLflow run with additional metrics (e.g., validation/test).
        """
        self.logger.info(f"Updating MLflow run {run_id} with {len(metrics)} metric(s)...")
        try:
            with mlflow.start_run(run_id=run_id):
                mlflow.log_metrics(metrics, step=step)
            self.logger.info(f"  [OK] Metrics updated for run {run_id}")
            return True
        except Exception as e:
            self.logger.error(f"  [FAIL] Could not update metrics for run {run_id}: {str(e)}")
            return False
    
    def model_exists(
        self, 
        model_name: str, 
        train_years: Optional[List[int]] = None,
        hyperparameters: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Check if a model with matching configuration exists.
        
        Args:
            model_name: Name of the model to check
            train_years: Optional list of training years to match
            hyperparameters: Optional hyperparameters to match
        
        Returns:
            True if a matching model exists, False otherwise
        """
        self.logger.info(f"Checking if model '{model_name}' exists...")
        
        try:
            # Get the experiment
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            
            if experiment is None:
                self.logger.info(f"  Experiment '{self.experiment_name}' not found")
                return False
            
            # Build filter string
            filter_string = f"tags.model_name = '{model_name}'"
            
            # Search for runs matching the model name
            runs = self.client.search_runs(
                experiment_ids=[experiment.experiment_id],
                filter_string=filter_string
            )
            
            if not runs:
                self.logger.info(f"  No runs found for model '{model_name}'")
                return False
            
            # If train_years or hyperparameters specified, check for matching configuration
            if train_years is not None or hyperparameters is not None:
                train_years_str = str(train_years) if train_years is not None else None
                
                for run in runs:
                    # Check train_years match
                    if train_years_str is not None:
                        run_train_years = run.data.tags.get('train_years', '')
                        if run_train_years != train_years_str:
                            continue
                    
                    # Check hyperparameters match
                    if hyperparameters is not None:
                        run_params = dict(run.data.params)
                        # Compare relevant hyperparameters
                        params_match = all(
                            str(run_params.get(key, '')) == str(value)
                            for key, value in hyperparameters.items()
                        )
                        if not params_match:
                            continue
                    
                    # If we get here, all specified criteria match
                    match_info = []
                    if train_years is not None:
                        match_info.append(f"train_years={train_years}")
                    if hyperparameters is not None:
                        match_info.append(f"hyperparameters={list(hyperparameters.keys())}")
                    
                    self.logger.info(f"  [OK] Found matching model with {', '.join(match_info)}")
                    return True
                
                # No matching model found
                mismatch_info = []
                if train_years is not None:
                    mismatch_info.append(f"train_years={train_years}")
                if hyperparameters is not None:
                    mismatch_info.append(f"hyperparameters={list(hyperparameters.keys())}")
                
                self.logger.info(f"  No model found with matching {', '.join(mismatch_info)}")
                return False
            
            # If no train_years or hyperparameters specified, just check if any model exists
            self.logger.info(f"  [OK] Found {len(runs)} run(s) for model '{model_name}'")
            return True
            
        except Exception as e:
            self.logger.error(f"  Error checking model existence: {str(e)}")
            return False
    
    def get_best_run(
        self, 
        metric: str = "val_mae", 
        ascending: bool = True
    ) -> Optional[Dict]:
        """
        Get the best run based on a metric.
        
        Args:
            metric: Metric name to sort by (e.g., 'val_mae', 'test_rmse')
            ascending: If True, lower values are better; if False, higher values are better
        
        Returns:
            Dictionary with run information, or None if no runs found
        """
        self.logger.info(f"Finding best run by {metric} ({'ascending' if ascending else 'descending'})...")
        
        try:
            # Get the experiment
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            
            if experiment is None:
                self.logger.warning(f"Experiment '{self.experiment_name}' not found")
                return None
            
            # Search for runs
            order_by = f"metrics.{metric} {'ASC' if ascending else 'DESC'}"
            runs = self.client.search_runs(
                experiment_ids=[experiment.experiment_id],
                order_by=[order_by],
                max_results=1
            )
            
            if not runs:
                self.logger.info("No runs found")
                return None
            
            best_run = runs[0]
            
            result = {
                'run_id': best_run.info.run_id,
                'model_name': best_run.data.tags.get('model_name', 'unknown'),
                'metrics': dict(best_run.data.metrics),
                'params': dict(best_run.data.params),
                'tags': dict(best_run.data.tags)
            }
            
            self.logger.info(f"  [OK] Best run: {result['model_name']} (run_id: {result['run_id']})")
            self.logger.info(f"    {metric}: {result['metrics'].get(metric, 'N/A')}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error finding best run: {str(e)}")
            return None
    
    def list_models(self) -> List[Dict]:
        """
        List all logged models with their metrics.
        
        Returns:
            List of dictionaries containing run information
        """
        self.logger.info("Listing all models...")
        
        try:
            # Get the experiment
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            
            if experiment is None:
                self.logger.warning(f"Experiment '{self.experiment_name}' not found")
                return []
            
            # Search for all runs
            runs = self.client.search_runs(
                experiment_ids=[experiment.experiment_id]
            )
            
            models = []
            for run in runs:
                model_info = {
                    'run_id': run.info.run_id,
                    'model_name': run.data.tags.get('model_name', 'unknown'),
                    'training_date': run.data.tags.get('training_date', 'unknown'),
                    'params': dict(run.data.params),
                    'metrics': dict(run.data.metrics),
                    'tags': dict(run.data.tags)
                }
                models.append(model_info)
            
            self.logger.info(f"  Found {len(models)} model(s)")
            
            return models
            
        except Exception as e:
            self.logger.error(f"Error listing models: {str(e)}")
            return []

    def validate_model_metadata(
        self,
        run_id: str,
        expected_train_years: Optional[List[int]] = None,
        expected_feature_columns: Optional[List[str]] = None,
        expected_hyperparameters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Validate that saved model metadata matches current configuration.
        
        Args:
            run_id: MLflow run ID to validate
            expected_train_years: Expected training years
            expected_feature_columns: Expected feature column names
            expected_hyperparameters: Expected hyperparameters
        
        Returns:
            Dictionary with validation results:
            {
                'valid': bool,
                'mismatches': List[str],
                'metadata': Dict
            }
        """
        self.logger.info(f"Validating metadata for run_id: {run_id}...")
        
        validation_result = {
            'valid': True,
            'mismatches': [],
            'metadata': {}
        }
        
        try:
            # Get run information
            run = self.client.get_run(run_id)
            
            # Extract metadata from tags
            tags = run.data.tags
            validation_result['metadata'] = dict(tags)
            
            # Validate train_years
            if expected_train_years is not None:
                stored_train_years_str = tags.get('train_years', '')
                expected_train_years_str = str(expected_train_years)
                
                if stored_train_years_str != expected_train_years_str:
                    mismatch = (
                        f"train_years mismatch: "
                        f"expected {expected_train_years_str}, "
                        f"found {stored_train_years_str}"
                    )
                    validation_result['mismatches'].append(mismatch)
                    validation_result['valid'] = False
                    self.logger.warning(f"  [FAIL] {mismatch}")
                else:
                    self.logger.info(f"  [OK] train_years match: {expected_train_years_str}")
            
            # Validate feature_columns
            if expected_feature_columns is not None:
                stored_features_str = tags.get('feature_columns', '')
                expected_features_str = str(expected_feature_columns)
                
                if stored_features_str != expected_features_str:
                    mismatch = (
                        f"feature_columns mismatch: "
                        f"expected {len(expected_feature_columns)} features, "
                        f"found different configuration"
                    )
                    validation_result['mismatches'].append(mismatch)
                    validation_result['valid'] = False
                    self.logger.warning(f"  [FAIL] {mismatch}")
                else:
                    self.logger.info(f"  [OK] feature_columns match")
            
            # Validate hyperparameters
            if expected_hyperparameters is not None:
                params = run.data.params
                
                for param_name, expected_value in expected_hyperparameters.items():
                    stored_value = params.get(param_name, '')
                    expected_value_str = str(expected_value)
                    
                    if stored_value != expected_value_str:
                        mismatch = (
                            f"hyperparameter '{param_name}' mismatch: "
                            f"expected {expected_value_str}, "
                            f"found {stored_value}"
                        )
                        validation_result['mismatches'].append(mismatch)
                        validation_result['valid'] = False
                        self.logger.warning(f"  [FAIL] {mismatch}")
                
                hyperparam_mismatch_present = any(
                    'hyperparameter' in m for m in validation_result['mismatches']
                )
                if validation_result['valid'] or not hyperparam_mismatch_present:
                    self.logger.info(f"  [OK] hyperparameters match")
            
            if validation_result['valid']:
                self.logger.info("  [OK] All metadata validation checks passed")
            else:
                self.logger.warning(
                    f"  [FAIL] Metadata validation failed with {len(validation_result['mismatches'])} mismatch(es)"
                )
            
            return validation_result
            
        except Exception as e:
            self.logger.error(f"Error validating metadata: {str(e)}")
            validation_result['valid'] = False
            validation_result['mismatches'].append(f"Validation error: {str(e)}")
            return validation_result
    
    def get_model_by_config(
        self,
        model_name: str,
        train_years: List[int],
        hyperparameters: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict]:
        """
        Get a model run that matches the specified configuration.
        
        Args:
            model_name: Name of the model
            train_years: Training years to match
            hyperparameters: Optional hyperparameters to match
        
        Returns:
            Dictionary with run information if found, None otherwise
        """
        search_info = [f"train_years={train_years}"]
        if hyperparameters:
            search_info.append(f"hyperparameters={list(hyperparameters.keys())}")
        
        self.logger.info(
            f"Searching for model '{model_name}' with {', '.join(search_info)}..."
        )
        
        try:
            # Get the experiment
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            
            if experiment is None:
                self.logger.warning(f"Experiment '{self.experiment_name}' not found")
                return None
            
            # Build filter string
            filter_string = f"tags.model_name = '{model_name}'"
            
            # Search for runs
            runs = self.client.search_runs(
                experiment_ids=[experiment.experiment_id],
                filter_string=filter_string
            )
            
            # Find matching run
            train_years_str = str(train_years)
            
            for run in runs:
                # Check train_years match
                run_train_years = run.data.tags.get('train_years', '')
                if run_train_years != train_years_str:
                    continue
                
                # Check hyperparameters match if specified
                if hyperparameters is not None:
                    run_params = dict(run.data.params)
                    params_match = all(
                        str(run_params.get(key, '')) == str(value)
                        for key, value in hyperparameters.items()
                    )
                    if not params_match:
                        continue
                
                # If we get here, all criteria match
                result = {
                    'run_id': run.info.run_id,
                    'model_name': run.data.tags.get('model_name', 'unknown'),
                    'training_date': run.data.tags.get('training_date', 'unknown'),
                    'metrics': dict(run.data.metrics),
                    'params': dict(run.data.params),
                    'tags': dict(run.data.tags)
                }
                
                self.logger.info(f"  [OK] Found matching model (run_id: {result['run_id']})")
                return result
            
            self.logger.info("  No matching model found")
            return None
            
        except Exception as e:
            self.logger.error(f"Error searching for model: {str(e)}")
            return None
