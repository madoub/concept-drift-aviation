"""
Model evaluation module for flight delay prediction.
"""
import logging
import json
from pathlib import Path
from typing import Dict
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class ModelEvaluator:
    """
    Evaluates machine learning models for flight delay prediction.
    
    Calculates metrics:
    - Mean Absolute Error (MAE)
    - Root Mean Squared Error (RMSE)
    - R-squared (R²) score
    """
    
    def __init__(self):
        """Initialize the ModelEvaluator."""
        self.logger = logging.getLogger(__name__)
        
        # Storage for evaluation metrics per model
        self.metrics: Dict[str, Dict] = {}
    
    def evaluate(
        self,
        model: BaseEstimator,
        X: pd.DataFrame,
        y: pd.Series,
        dataset_name: str
    ) -> Dict[str, float]:
        """
        Evaluate model and return metrics (MAE, RMSE, R²).
        
        Args:
            model: Trained model to evaluate
            X: Features for evaluation
            y: True labels
            dataset_name: Name of the dataset (e.g., 'validation', 'test')
            
        Returns:
            Dictionary containing MAE, RMSE, and R² metrics
        """
        self.logger.info(f"Evaluating model on {dataset_name} set ({len(X):,} samples)...")
        
        # Make predictions
        y_pred = model.predict(X)
        
        # Calculate metrics
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        r2 = r2_score(y, y_pred)
        
        # Store metrics
        metrics = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
        
        self.logger.info(f"  MAE:  {mae:.4f}")
        self.logger.info(f"  RMSE: {rmse:.4f}")
        self.logger.info(f"  R²:   {r2:.4f}")
        
        return metrics
    
    def compare_models(
        self,
        models: Dict[str, BaseEstimator],
        X_val: pd.DataFrame,
        y_val: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> pd.DataFrame:
        """
        Compare all models on validation and test sets.
        
        Args:
            models: Dictionary mapping model names to trained models
            X_val: Validation features
            y_val: Validation labels
            X_test: Test features
            y_test: Test labels
            
        Returns:
            DataFrame with comparison metrics for all models
        """
        self.logger.info("=" * 80)
        self.logger.info("Model Comparison")
        self.logger.info("=" * 80)
      
        comparison_results = []
     
        for model_name, model in models.items():
            self.logger.info(f"\n{model_name}:")
            self.logger.info("-" * 40)           
            # Evaluate on validation set
            self.logger.info("Validation Set:")
            val_metrics = self.evaluate(model, X_val, y_val, 'validation')
         
            # Evaluate on test set
            self.logger.info("\nTest Set:")
            test_metrics = self.evaluate(model, X_test, y_test, 'test')
            
            # Store metrics for this model
            model_key = model_name
            if model_key not in self.metrics:
                self.metrics[model_key] = {}
            
            self.metrics[model_key]['validation'] = val_metrics
            self.metrics[model_key]['test'] = test_metrics
            
            # Add to comparison results
            comparison_results.append({
                'model': model_name,
                'val_mae': val_metrics['mae'],
                'val_rmse': val_metrics['rmse'],
                'val_r2': val_metrics['r2'],
                'test_mae': test_metrics['mae'],
                'test_rmse': test_metrics['rmse'],
                'test_r2': test_metrics['r2']
            })
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(comparison_results)
        
        # Sort by validation MAE (lower is better)
        comparison_df = comparison_df.sort_values('val_mae')
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info("Comparison Summary:")
        self.logger.info("=" * 80)
        self.logger.info("\n" + comparison_df.to_string(index=False))
        self.logger.info("=" * 80)
        
        return comparison_df
    
    def generate_report(self, output_path: str) -> None:
        """
        Generate comparison report as JSON and CSV.
        
        Args:
            output_path: Base path for output files (without extension)
                        Will create both .json and .csv files
        """
        if not self.metrics:
            self.logger.warning("No metrics available to generate report")
            return
        
        self.logger.info("Generating evaluation report...")
        
        # Create output directory if it doesn't exist
        output_path_obj = Path(output_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)
        
        # Prepare data for report
        report_data = []
        
        for model_name, datasets in self.metrics.items():
            model_entry = {'model': model_name}
            
            # Add validation metrics if available
            if 'validation' in datasets:
                val_metrics = datasets['validation']
                model_entry['val_mae'] = val_metrics['mae']
                model_entry['val_rmse'] = val_metrics['rmse']
                model_entry['val_r2'] = val_metrics['r2']
            
            # Add test metrics if available
            if 'test' in datasets:
                test_metrics = datasets['test']
                model_entry['test_mae'] = test_metrics['mae']
                model_entry['test_rmse'] = test_metrics['rmse']
                model_entry['test_r2'] = test_metrics['r2']
            
            report_data.append(model_entry)
        
        # Create DataFrame
        report_df = pd.DataFrame(report_data)
        
        # Sort by validation MAE if available
        if 'val_mae' in report_df.columns:
            report_df = report_df.sort_values('val_mae')
        
        # Save as CSV
        csv_path = f"{output_path}.csv"
        report_df.to_csv(csv_path, index=False)
        self.logger.info(f"  CSV report saved to: {csv_path}")
        
        # Save as JSON
        json_path = f"{output_path}.json"
        # Determine best_model safely and on its own line for readability
        if 'val_mae' in report_df.columns and len(report_df) > 0:
            best_model = report_df.iloc[0]['model']
        else:
            best_model = None

        report_dict = {
            'models': report_data,
            'summary': {
                'total_models': len(report_data),
                'best_model': best_model
            }
        }
        
        with open(json_path, 'w') as f:
            json.dump(report_dict, f, indent=2)
        
        self.logger.info(f"  JSON report saved to: {json_path}")
        self.logger.info("Report generation complete")
