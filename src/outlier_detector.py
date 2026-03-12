"""
Module for detecting and removing outliers from flight data.
"""
import logging
from typing import Dict, Optional, Tuple
import pandas as pd
import numpy as np

class OutlierDetector:
    """
    Detects and removes outliers from data based on configuration.
    
    Supported methods:
    - Quantile-based removal (e.g., remove top/bottom 1%)
    - Threshold-based removal (e.g., remove delays < -60 or > 720 minutes)
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the OutlierDetector.
        
        Args:
            config: Configuration dictionary containing 'data_cleaning' section.
        """
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        
        # Extract outlier removal config
        self.cleaning_config = self.config.get('data_cleaning', {}).get('outlier_removal', {})
        self.enabled = self.cleaning_config.get('enabled', False)
        
        # DEBUG LOGGING
        self.logger.info(f"OutlierDetector initialized. Config keys: {list(self.config.keys())}")
        self.logger.info(f"Cleaning config: {self.cleaning_config}")
        self.logger.info(f"Enabled: {self.enabled}")
        
        self.method = self.cleaning_config.get('method', 'quantile')
        self.params = self.cleaning_config.get('params', {})
        
    def remove_outliers(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """
        Remove outliers from the DataFrame based on the target column.
        
        Args:
            df: Input DataFrame
            target_column: Name of the column to check for outliers (usually the target variable)
            
        Returns:
            DataFrame with outliers removed
        """
        if not self.enabled:
            self.logger.info("Outlier removal is disabled.")
            return df
            
        if target_column not in df.columns:
            self.logger.warning(f"Target column '{target_column}' not found. Skipping outlier removal.")
            return df
            
        initial_count = len(df)
        self.logger.info(f"Starting outlier removal (Method: {self.method}) on '{target_column}'...")
        
        if self.method == 'quantile':
            df_cleaned = self._remove_by_quantile(df, target_column)
        elif self.method == 'threshold':
            df_cleaned = self._remove_by_threshold(df, target_column)
        else:
            self.logger.warning(f"Unknown outlier removal method: {self.method}. Skipping.")
            return df
            
        final_count = len(df_cleaned)
        removed_count = initial_count - final_count
        removed_pct = (removed_count / initial_count) * 100
        
        self.logger.info(f"Outlier removal complete. Removed {removed_count:,} records ({removed_pct:.2f}%).")
        self.logger.info(f"Records remaining: {final_count:,}")
        
        return df_cleaned
        
    def _remove_by_quantile(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """Remove outliers using quantile method."""
        lower_q = self.params.get('lower_quantile', 0.01)
        upper_q = self.params.get('upper_quantile', 0.99)
        
        lower_bound = df[col].quantile(lower_q)
        upper_bound = df[col].quantile(upper_q)
        
        self.logger.info(f"Quantile bounds ({lower_q:.2f} - {upper_q:.2f}): [{lower_bound:.2f}, {upper_bound:.2f}]")
        
        mask = (df[col] >= lower_bound) & (df[col] <= upper_bound)
        return df[mask].copy()
        
    def _remove_by_threshold(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """Remove outliers using fixed thresholds."""
        min_val = self.params.get('min_delay', -60)
        max_val = self.params.get('max_delay', 720)
        
        self.logger.info(f"Threshold bounds: [{min_val}, {max_val}]")
        
        mask = (df[col] >= min_val) & (df[col] <= max_val)
        return df[mask].copy()
