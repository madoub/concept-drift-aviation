"""
Hyperparameter tuning module for flight delay prediction models using Optuna.
"""
import logging
import time
from typing import Dict, Tuple, Optional, Any
import pandas as pd
import optuna
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_val_score, KFold
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor

class HyperparameterTuner:
    """
    Performs hyperparameter tuning for machine learning models using Optuna.
    
    Supports:
    - RandomForestRegressor
    - XGBRegressor
    - LGBMRegressor
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the HyperparameterTuner.
        
        Args:
            config: Configuration dictionary containing:
                - n_cv_folds: Number of cross-validation folds (default: 5)
                - n_tuning_iterations: Number of trials (default: 50)
                - random_seed: Random seed for reproducibility (default: 42)
                - device: 'cpu' or 'gpu' (default: 'cpu')
        """
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        
        # Get tuning parameters from config
        self.n_cv_folds = self.config.get('n_cv_folds', 5)
        self.n_tuning_iterations = self.config.get('n_tuning_iterations', 50)
        self.random_seed = self.config.get('random_seed', 42)
        self.device = self.config.get('device', 'cpu')
        
        # Get n_jobs from config
        self.n_jobs = self.config.get('training', {}).get('n_jobs', -2)
        
        # Adjust n_jobs for GPU
        if self.device == 'gpu':
            self.n_jobs = 1
        
        # Storage for best parameters found
        self.best_params: Dict[str, Dict] = {}
        
        # Storage for cross-validation results
        self.cv_results: Dict[str, Dict] = {}
        
        # Set optuna logging to warning to avoid clutter
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    def tune(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        model_name: str,
        model: BaseEstimator,
        default_params: Optional[Dict] = None
    ) -> Tuple[BaseEstimator, Dict]:
        """
        Tune hyperparameters using Optuna with cross-validation.
        
        Args:
            X_train: Training features
            y_train: Training labels
            model_name: Name of the model ('random_forest', 'xgboost', 'lightgbm')
            model: Base model instance (used for reference, new instances created during tuning)
            
        Returns:
            Tuple of (best_model, best_params)
            
        Raises:
            ValueError: If model_name is not supported
        """
        self.logger.info("=" * 80)
        self.logger.info(f"Starting Hyperparameter Tuning for {model_name} using Optuna")
        self.logger.info(f"Device: {self.device}")
        self.logger.info("=" * 80)
        
        self.logger.info(f"Training data: {len(X_train):,} samples, {len(X_train.columns)} features")
        self.logger.info(f"Cross-validation folds: {self.n_cv_folds}")
        
        if default_params:
            self.logger.info("Mode: Fixed Parameters (Training)")
            self.logger.info(f"Number of trials: 1")
            self.n_tuning_iterations = 1
        else:
            self.logger.info("Mode: Hyperparameter Search (Tuning)")
            self.logger.info(f"Number of trials: {self.n_tuning_iterations}")
        
        start_time = time.time()
        
        # Define objective function for Optuna
        def objective(trial):
            if default_params:
                # Use provided fixed parameters
                params = default_params.copy()
                # Ensure n_jobs and device settings are applied
                system_params = self._apply_device_settings(model_name)
                params.update(system_params)
            else:
                # Suggest parameters
                params = self._suggest_params(trial, model_name)
            
            # Create model with suggested params
            if model_name == 'random_forest':
                estimator = RandomForestRegressor(**params)
            elif model_name == 'xgboost':
                estimator = xgb.XGBRegressor(**params)
            elif model_name == 'lightgbm':
                estimator = lgb.LGBMRegressor(**params)
            else:
                raise ValueError(f"Unsupported model: {model_name}")
            
            # Perform TimeSeries Cross-Validation
            # Use TimeSeriesSplit to prevent data leakage (future data predicting past)
            from sklearn.model_selection import TimeSeriesSplit
            tscv = TimeSeriesSplit(n_splits=self.n_cv_folds)
            
            # Use negative MAE because cross_val_score maximizes
            scores = cross_val_score(
                estimator, 
                X_train, 
                y_train, 
                cv=tscv, 
                scoring='neg_mean_absolute_error',
                n_jobs=self.n_jobs
            )
            
            return -scores.mean() # Return positive MAE (minimize this)

        # Create study
        study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=self.random_seed))
        
        try:
            self.logger.info("Starting Optuna optimization...")
            
            study.optimize(objective, n_trials=self.n_tuning_iterations)
            
            tuning_time = time.time() - start_time
            
            # Get best results
            best_params = study.best_params
            best_cv_score = study.best_value
            
            # Add fixed parameters back to best_params for final model training
            fixed_params = self._apply_device_settings(model_name)
            best_params.update(fixed_params)
            
            # Store results
            self.best_params[model_name] = best_params
            self.cv_results[model_name] = {
                'best_cv_score': best_cv_score,
                'best_params': best_params,
                'tuning_time_seconds': tuning_time,
                'n_iterations': self.n_tuning_iterations,
                'cv_folds': self.n_cv_folds,
                'n_samples': len(X_train),
                'n_features': len(X_train.columns)
            }
            
            self.logger.info("=" * 80)
            self.logger.info("Tuning Results:")
            self.logger.info(f"  Best CV Score (MAE): {best_cv_score:.4f}")
            self.logger.info(f"  Tuning Time: {tuning_time:.2f} seconds")
            self.logger.info(f"  Best Parameters:")
            for param, value in best_params.items():
                self.logger.info(f"    {param}: {value}")
            self.logger.info("=" * 80)
            
            # Retrain best model on full training data
            self.logger.info("Retraining best model on full training set...")
            if model_name == 'random_forest':
                best_model = RandomForestRegressor(**best_params)
            elif model_name == 'xgboost':
                best_model = xgb.XGBRegressor(**best_params)
            elif model_name == 'lightgbm':
                best_model = lgb.LGBMRegressor(**best_params)
            
            best_model.fit(X_train, y_train)
            
            return best_model, best_params
            
        except Exception as e:
            self.logger.error(f"Hyperparameter tuning failed for {model_name}: {str(e)}")
            raise

    def _suggest_params(self, trial: optuna.Trial, model_name: str) -> Dict[str, Any]:
        """
        Suggest hyperparameters for a specific model.
        """
        params = self._apply_device_settings(model_name)
        
        if model_name == 'random_forest':
            params.update({
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_categorical('max_depth', [None, 10, 20, 30, 40, 50]),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
                'bootstrap': trial.suggest_categorical('bootstrap', [True, False])
            })
            
        elif model_name == 'xgboost':
            params.update({
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'gamma': trial.suggest_float('gamma', 0, 0.5),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 1)
            })
            
        elif model_name == 'lightgbm':
            params.update({
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', -1, 50),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'num_leaves': trial.suggest_int('num_leaves', 20, 150),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 1),
            })
            
        return params

    def _apply_device_settings(self, model_name: str) -> Dict[str, Any]:
        """
        Apply device settings to model parameters.
        """
        params = {
            'random_state': self.random_seed,
            'n_jobs': self.n_jobs,
        }
                   
        if model_name == 'xgboost':
            if self.device == 'gpu':
                params['device'] = 'cuda'
                params['tree_method'] = 'hist' 
            else:
                params['device'] = 'cpu'
                
        elif model_name == 'lightgbm':
            if self.device == 'gpu':
                params['device'] = 'gpu'
            else:
                params['device'] = 'cpu'
                
        return params
    
    def get_best_params(self, model_name: str) -> Optional[Dict]:
        return self.best_params.get(model_name)
    
    def get_cv_results(self, model_name: str) -> Optional[Dict]:
        return self.cv_results.get(model_name)
    
    def get_all_results(self) -> Dict[str, Dict]:
        return self.cv_results
