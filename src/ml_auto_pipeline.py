"""
Automated ML Pipeline that iterates over years and training combinations.

For each anchor year Y among available data years, trains models on all
combinations of years that include Y and are subsets of years <= Y.
Then evaluates each trained model on each following year (> Y) independently
and logs per-year test metrics to MLflow.
"""
import logging
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import itertools
import re

import pandas as pd

from src.data_pipeline import DataPipeline
from src.feature_engineer import FlightFeatureEngineer
from src.hyperparameter_tuner import HyperparameterTuner
from src.outlier_detector import OutlierDetector
from src.mlflow_manager import MLflowModelManager
from src.model_evaluator import ModelEvaluator


class MLAutoPipeline:
    def __init__(self, config: Dict):
        self.logger = logging.getLogger(__name__)
        self.config = config

        # Components
        self.feature_engineer = FlightFeatureEngineer(config=config.get('features', {}))
        self.outlier_detector = OutlierDetector(config=config)
        tuner_config = {
            'n_cv_folds': config.get('training', {}).get('n_cv_folds', 5),
            'n_tuning_iterations': config.get('training', {}).get('n_tuning_iterations', 50),
            'random_seed': config.get('random_seed', 42),
            'device': config.get('training', {}).get('device', 'gpu')
        }
        self.tuner = HyperparameterTuner(config=tuner_config)
        self.evaluator = ModelEvaluator()

        mlflow_uri = config.get('mlflow_tracking_uri', 'mlruns')
        self.mlflow_manager = MLflowModelManager(
            tracking_uri=mlflow_uri,
            experiment_name='flight-delay-prediction-auto'
        )

    def run(self) -> Dict:
        """Run automated experiments across years and training combinations."""
        data_dir = self.config.get('data', {}).get('data_dir', 'data/Flights_20')

        available_years = self._discover_available_years(data_dir)
        if not available_years:
            raise ValueError("No years discovered in data directory")

        self.logger.info(f"Available years discovered: {available_years}")

        # Load and validate ALL data once, then reuse
        self.logger.info("Loading and validating full dataset once for all experiments...")
        full_pipeline = DataPipeline(data_dir=data_dir, years=available_years, output_dir='data/processed')
        df_all, _ = full_pipeline.run(save_format='parquet')
        
        # Build fast access by year
        df_by_year = self._group_by_year(df_all)
        missing_years = [y for y in available_years if y not in df_by_year or df_by_year[y].empty]
        if missing_years:
            self.logger.warning(f"No records found for years: {missing_years}")

        results_summary = []

        for anchor_year in available_years:
            past_years = [y for y in available_years if y <= anchor_year]
            future_years = [y for y in available_years if y > anchor_year]

            if not future_years:
                self.logger.info(f"Skipping anchor_year={anchor_year}: no future years for testing")
                continue

            # Build training combinations that must include anchor_year
            combos = self._build_training_combinations(anchor_year, past_years)
            self.logger.info(
                f"Anchor year {anchor_year}: {len(combos)} training combinations; future test years={future_years}"
            )

            for train_years in combos:
                try:
                    combo_result = self._run_single_experiment(
                        df_by_year=df_by_year,
                        train_years=train_years,
                        future_years=future_years,
                        anchor_year=anchor_year
                    )
                    results_summary.append(combo_result)
                except Exception as e:
                    self.logger.error(f"Experiment failed for train_years={train_years}: {str(e)}")
                    self.logger.error(traceback.format_exc())
                    continue

        return { 'experiments': results_summary }

    def _run_single_experiment(
        self,
        df_by_year: Dict[int, pd.DataFrame],
        train_years: List[int],
        future_years: List[int],
        anchor_year: int
    ) -> Dict:
        """
        Train models on train_years and evaluate on each future year independently.
        Logs per-year test metrics to MLflow.
        """
        # Assemble training data from preloaded DataFrame
        self.logger.info(f"Preparing training data for years={train_years}")
        train_parts = [df_by_year[y] for y in train_years if y in df_by_year and not df_by_year[y].empty]
        if not train_parts:
            raise ValueError(f"No training data available for years={train_years}")
        train_df = pd.concat(train_parts, ignore_index=True)

        # Fit feature engineering on training data
        y_train = self.feature_engineer.create_label(train_df)
        X_train = self.feature_engineer.fit_transform(train_df, y_train)

        # Outlier removal on training
        target_col = 'target_for_outlier_removal'
        temp = X_train.copy()
        temp[target_col] = y_train
        temp = self.outlier_detector.remove_outliers(temp, target_col)
        X_train = temp.drop(columns=[target_col])
        y_train = temp[target_col]

        # Train models
        models_to_train = self.config.get('training', {}).get('models_to_train', ['random_forest'])
        hyperparameter_tuning = self.config.get('training', {}).get('hyperparameter_tuning', False)

        trained_models: Dict[str, object] = {}
        for model_name in models_to_train:
            self.logger.info(f"Training model {model_name} for train_years={train_years} (anchor={anchor_year})")
            try:
                if hyperparameter_tuning:
                    tuned_model, _ = self.tuner.tune(X_train, y_train, model_name, None)
                else:
                    default_params = self.config.get('model_params', {}).get(model_name, {})
                    tuned_model, _ = self.tuner.tune(X_train, y_train, model_name, None, default_params=default_params)
                trained_models[model_name] = tuned_model
            except Exception as e:
                self.logger.error(f"Training failed for {model_name}: {str(e)}")
                self.logger.error(traceback.format_exc())
                continue

        # For each model, save to MLflow and evaluate on each future year
        experiment_results = {
            'anchor_year': anchor_year,
            'train_years': train_years,
            'models': {}
        }

        for model_name, model in trained_models.items():
            # Save model with rich metadata
            params = model.get_params() if hasattr(model, 'get_params') else {}
            tuning_results = self.tuner.get_cv_results(model_name) or {}
            metrics = {}
            if tuning_results:
                metrics['best_cv_score'] = tuning_results.get('best_cv_score', 0)
                metrics['tuning_time_seconds'] = tuning_results.get('tuning_time_seconds', 0)
                metrics['n_features'] = tuning_results.get('n_features', len(X_train.columns))
                metrics['n_samples'] = tuning_results.get('n_samples', len(X_train))

            metadata = {
                'anchor_year': anchor_year,
                'train_years': train_years,
                'feature_columns': X_train.columns.tolist(),
                'n_features': len(X_train.columns)
            }

            run_name = f"{model_name}-anchor-{anchor_year}-train-{','.join(map(str, train_years))}"
            run_id = self.mlflow_manager.log_model(
                model=model,
                model_name=model_name,
                params=params,
                metrics=metrics,
                metadata=metadata,
                input_example=X_train.head(),
                run_name=run_name
            )

            # Evaluate on each future year independently and log metrics
            model_results = { 'run_id': run_id, 'tests': {} }
            for test_year in future_years:
                try:
                    self.logger.info(f"Evaluating {model_name} on future year {test_year}")
                    test_df = df_by_year.get(test_year)
                    if test_df is None or len(test_df) == 0:
                        self.logger.warning(f"No test data for year {test_year}; skipping")
                        continue

                    X_test = self.feature_engineer.transform(test_df)
                    y_test = self.feature_engineer.create_label(test_df)

                    # Evaluate
                    metrics_year = self.evaluator.evaluate(model, X_test, y_test, dataset_name=f"test_{test_year}")

                    # Persist per-year metrics to MLflow (names include year)
                    per_year_metrics = {
                        f"test_mae_{test_year}": float(metrics_year['mae']),
                        f"test_rmse_{test_year}": float(metrics_year['rmse']),
                        f"test_r2_{test_year}": float(metrics_year['r2'])
                    }
                    self.mlflow_manager.update_run_metrics(run_id, per_year_metrics, step=test_year)

                    model_results['tests'][test_year] = metrics_year
                except Exception as e:
                    self.logger.error(f"Evaluation failed on year {test_year}: {str(e)}")
                    self.logger.error(traceback.format_exc())
                    continue

            experiment_results['models'][model_name] = model_results

        return experiment_results

    def _build_training_combinations(self, anchor_year: int, past_years: List[int]) -> List[List[int]]:
        """Build all training combos including anchor_year from past_years."""
        prior = [y for y in past_years if y != anchor_year]
        combos = []
        # subsets of prior years; ensure current anchor is included
        for r in range(0, len(prior) + 1):
            for subset in itertools.combinations(prior, r):
                candidate = sorted(list(subset) + [anchor_year])
                combos.append(candidate)
        # Remove duplicates and sort each list
        normalized = []
        seen = set()
        for c in combos:
            t = tuple(c)
            if t not in seen:
                seen.add(t)
                normalized.append(list(t))
        return normalized

    def _discover_available_years(self, data_dir: str) -> List[int]:
        """Discover available years by scanning filenames in data_dir."""
        path = Path(data_dir)
        if not path.exists():
            return []
        years = set()
        pattern = re.compile(r"Flights_(\d{4})")
        for p in path.glob("Flights_*.csv"):
            m = pattern.search(p.name)
            if m:
                years.add(int(m.group(1)))
        for p in path.glob("Flights_*.csv.gz"):
            m = pattern.search(p.name)
            if m:
                years.add(int(m.group(1)))
        return sorted(years)

    def _group_by_year(self, df_all: pd.DataFrame) -> Dict[int, pd.DataFrame]:
        """Group a validated DataFrame by year using the FILED OFF BLOCK TIME column."""
        time_col = 'FILED OFF BLOCK TIME'
        if time_col not in df_all.columns:
            raise ValueError(f"Required time column '{time_col}' not found in data")
        df = df_all.copy()
        # Ensure datetime
        if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
        df['__year__'] = df[time_col].dt.year
        by_year = {}
        for year, group in df.groupby('__year__'):
            by_year[int(year)] = group.drop(columns=['__year__'])
        return by_year
